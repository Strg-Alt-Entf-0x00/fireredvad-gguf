#include "fireredvad/converter.h"

#include "pytorch_checkpoint.hpp"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <system_error>
#include <vector>

namespace fireredvad {
namespace {

std::atomic<std::uint64_t> temporary_file_counter{0};

struct TensorSource {
    std::vector<int64_t> shape;
    std::filesystem::path file;
    std::vector<float> values;
};

struct InterchangeModel {
    std::string model_type;
    std::vector<float> mean;
    std::vector<float> variance;
    std::map<std::string, TensorSource> tensors;
};

struct EncodedTensor {
    std::string name;
    std::vector<int64_t> shape;
    ggml_type type;
    std::vector<float> f32;
    std::vector<ggml_bf16_t> bf16;
    std::vector<int16_t> i16;
    std::vector<int8_t> i8;
    std::vector<float> scales;
    bool per_channel = false;
};

bool fail(std::string* error, const std::string& message) {
    if (error) {
        *error = message;
    }
    return false;
}

bool read_values(std::istringstream& line, size_t count, std::vector<float>& values) {
    values.resize(count);
    for (float& value : values) {
        if (!(line >> value) || !std::isfinite(value)) {
            return false;
        }
    }
    std::string extra;
    return !(line >> extra);
}

bool parse_manifest(const std::filesystem::path& path, InterchangeModel& model, std::string* error) {
    std::ifstream input(path);
    if (!input) {
        return fail(error, "Cannot open safe interchange manifest: " + path.string() +
            ". For original model.pth.tar plus cmvn.ark, use the native checkpoint conversion API.");
    }

    std::string line;
    if (!std::getline(input, line) || line != "FIREREDVAD_SAFE 1") {
        return fail(error, "Unsupported input. Expected FIREREDVAD_SAFE 1 manifest or use the native checkpoint conversion API.");
    }

    bool have_model = false;
    bool have_mean = false;
    bool have_variance = false;
    const auto base = std::filesystem::absolute(path).parent_path();
    size_t line_number = 1;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream row(line);
        std::string field;
        row >> field;
        if (field == "model") {
            std::string value, extra;
            if (have_model || !(row >> value) || (row >> extra)) {
                return fail(error, "Invalid or duplicate model declaration at line " + std::to_string(line_number));
            }
            if (value != "vad" && value != "stream-vad" && value != "aed") {
                return fail(error, "Unsupported model type at line " + std::to_string(line_number));
            }
            model.model_type = value;
            have_model = true;
        } else if (field == "cmvn_mean" || field == "cmvn_variance") {
            auto& target = field == "cmvn_mean" ? model.mean : model.variance;
            bool& seen = field == "cmvn_mean" ? have_mean : have_variance;
            if (seen || !read_values(row, 80, target)) {
                return fail(error, "Invalid " + field + " at line " + std::to_string(line_number) +
                    " (expected exactly 80 finite float32 values)");
            }
            seen = true;
        } else if (field == "tensor") {
            std::string name;
            int rank = 0;
            if (!(row >> name >> rank) || rank < 1 || rank > 4) {
                return fail(error, "Invalid tensor declaration at line " + std::to_string(line_number));
            }
            TensorSource source;
            uint64_t elements = 1;
            for (int i = 0; i < rank; ++i) {
                int64_t dimension = 0;
                if (!(row >> dimension) || dimension <= 0 ||
                    elements > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(dimension)) {
                    return fail(error, "Invalid tensor shape at line " + std::to_string(line_number));
                }
                elements *= static_cast<uint64_t>(dimension);
                source.shape.push_back(dimension);
            }
            std::string relative_file, extra;
            if (!(row >> relative_file) || (row >> extra)) {
                return fail(error, "Invalid tensor file path at line " + std::to_string(line_number));
            }
            const std::filesystem::path relative(relative_file);
            if (relative.is_absolute()) {
                return fail(error, "Tensor paths must be relative to the manifest at line " + std::to_string(line_number));
            }
            source.file = (base / relative).lexically_normal();
            const auto rel = source.file.lexically_relative(base.lexically_normal());
            if (rel.empty() || *rel.begin() == "..") {
                return fail(error, "Tensor path escapes the manifest directory at line " + std::to_string(line_number));
            }
            if (!model.tensors.emplace(name, std::move(source)).second) {
                return fail(error, "Duplicate tensor name at line " + std::to_string(line_number) + ": " + name);
            }
        } else {
            return fail(error, "Unknown manifest record at line " + std::to_string(line_number) + ": " + field);
        }
    }

    if (!input.eof() || !have_model || !have_mean || !have_variance) {
        return fail(error, "Manifest is incomplete or could not be read");
    }
    for (float value : model.variance) {
        if (value <= 0.0f) {
            return fail(error, "CMVN variance values must be positive");
        }
    }
    return true;
}

std::set<std::string> expected_names(const std::string& model_type) {
    std::set<std::string> names = {
        "dfsmn.fc1.0.weight", "dfsmn.fc1.0.bias",
        "dfsmn.fc2.0.weight", "dfsmn.fc2.0.bias",
        "dfsmn.fsmn1.lookback_filter.weight",
        "dfsmn.dnns.0.weight", "dfsmn.dnns.0.bias",
        "out.weight", "out.bias",
    };
    if (model_type != "stream-vad") {
        names.insert("dfsmn.fsmn1.lookahead_filter.weight");
    }
    for (int i = 0; i < 7; ++i) {
        const std::string block = "dfsmn.fsmns." + std::to_string(i) + ".";
        names.insert(block + "fc1.0.weight");
        names.insert(block + "fc1.0.bias");
        names.insert(block + "fc2.weight");
        names.insert(block + "fsmn.lookback_filter.weight");
        if (model_type != "stream-vad") {
            names.insert(block + "fsmn.lookahead_filter.weight");
        }
    }
    return names;
}

bool validate_names(const InterchangeModel& model, std::string* error) {
    const auto expected = expected_names(model.model_type);
    if (model.tensors.size() != expected.size()) {
        return fail(error, "Wrong tensor count for " + model.model_type + ": expected " +
            std::to_string(expected.size()) + ", found " + std::to_string(model.tensors.size()));
    }
    for (const auto& name : expected) {
        if (!model.tensors.count(name)) {
            return fail(error, "Missing required tensor: " + name);
        }
    }
    const auto shape = [&model](const std::string& name) -> const std::vector<int64_t>& {
        return model.tensors.at(name).shape;
    };
    const auto is_shape = [&shape](const std::string& name, std::initializer_list<int64_t> expected_shape) {
        return shape(name) == std::vector<int64_t>(expected_shape);
    };
    if (!is_shape("dfsmn.fc1.0.weight", {256, 80}) ||
        !is_shape("dfsmn.fc1.0.bias", {256}) ||
        !is_shape("dfsmn.fc2.0.weight", {128, 256}) ||
        !is_shape("dfsmn.fc2.0.bias", {128})) {
        return fail(error, "Initial DFSMN tensors must use the FireRedVAD [256,80] -> [128,256] layout");
    }
    const auto validate_filter = [&shape, error](const std::string& name, int64_t channels) {
        const auto& dims = shape(name);
        if (dims.size() != 3 || dims[0] != channels || dims[1] != 1) {
            return fail(error, "Invalid FSMN filter shape: " + name);
        }
        return true;
    };
    if (!validate_filter("dfsmn.fsmn1.lookback_filter.weight", 128)) {
        return false;
    }
    if (model.model_type != "stream-vad" &&
        !validate_filter("dfsmn.fsmn1.lookahead_filter.weight", 128)) {
        return false;
    }
    const int64_t lookback = shape("dfsmn.fsmn1.lookback_filter.weight").back();
    const int64_t lookahead = model.model_type == "stream-vad" ? 0 :
        shape("dfsmn.fsmn1.lookahead_filter.weight").back();
    for (int i = 0; i < 7; ++i) {
        const std::string block = "dfsmn.fsmns." + std::to_string(i) + ".";
        const std::string lookback_filter = block + "fsmn.lookback_filter.weight";
        if (!is_shape(block + "fc1.0.weight", {256, 128}) ||
            !is_shape(block + "fc1.0.bias", {256}) ||
            !is_shape(block + "fc2.weight", {128, 256}) ||
            !validate_filter(lookback_filter, 128) ||
            shape(lookback_filter).back() != lookback) {
            return fail(error, "Invalid FSMN block tensors or lookback length: " + std::to_string(i));
        }
        if (model.model_type != "stream-vad") {
            const std::string filter = block + "fsmn.lookahead_filter.weight";
            if (!validate_filter(filter, 128) || shape(filter).back() != lookahead) {
                return fail(error, "Invalid FSMN block lookahead filter: " + std::to_string(i));
            }
        }
    }
    const int64_t classes = model.model_type == "aed" ? 3 : 1;
    if (!is_shape("dfsmn.dnns.0.weight", {256, 128}) ||
        !is_shape("dfsmn.dnns.0.bias", {256}) ||
        !is_shape("out.weight", {classes, 256}) ||
        !is_shape("out.bias", {classes})) {
        return fail(error, "Final DNN/output tensors do not match the selected FireRedVAD mode");
    }
    return true;
}

bool read_tensor(const TensorSource& source, std::vector<float>& values, std::string* error, const std::string& name) {
    uint64_t count = 1;
    for (int64_t dim : source.shape) {
        if (count > std::numeric_limits<size_t>::max() / static_cast<uint64_t>(dim)) {
            return fail(error, "Tensor is too large: " + name);
        }
        count *= static_cast<uint64_t>(dim);
    }
    if (count > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return fail(error, "Tensor is too large: " + name);
    }
    if (!source.values.empty()) {
        if (source.values.size() != count) {
            return fail(error, "In-memory tensor has an invalid element count: " + name);
        }
        values = source.values;
        if (!std::all_of(values.begin(), values.end(),
                [](float value) { return std::isfinite(value); })) {
            return fail(error, "Tensor contains NaN or infinity: " + name);
        }
        return true;
    }
    const size_t byte_count = static_cast<size_t>(count) * sizeof(float);
    std::ifstream file(source.file, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != static_cast<std::streamoff>(byte_count)) {
        return fail(error, "Tensor file has an invalid size or is missing: " + source.file.string());
    }
    values.resize(static_cast<size_t>(count));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(byte_count));
    if (!file) {
        return fail(error, "Failed reading tensor: " + name);
    }
    for (float value : values) {
        if (!std::isfinite(value)) {
            return fail(error, "Tensor contains NaN or infinity: " + name);
        }
    }
    return true;
}

bool quantize(
    const std::string& name,
    const TensorSource& source,
    fireredVADQuantization profile,
    EncodedTensor& encoded,
    std::string* error) {
    encoded.name = name;
    encoded.shape = source.shape;
    std::vector<float> values;
    if (!read_tensor(source, values, error, name)) {
        return false;
    }

    // Match the Python exporter: PyTorch lookahead kernels are reversed in time
    // before being stored because GGML depthwise convolution is cross-correlation.
    if (name.find("lookahead") != std::string::npos) {
        const size_t kernel = static_cast<size_t>(source.shape.back());
        const size_t channels = values.size() / kernel;
        for (size_t channel = 0; channel < channels; ++channel) {
            std::reverse(values.begin() + channel * kernel, values.begin() + (channel + 1) * kernel);
        }
    }

    if (profile == fireredVADQuantization::FP32) {
        encoded.type = GGML_TYPE_F32;
        encoded.f32 = std::move(values);
        return true;
    }
    if (profile == fireredVADQuantization::BF16) {
        encoded.type = GGML_TYPE_BF16;
        encoded.bf16.resize(values.size());
        ggml_fp32_to_bf16_row(values.data(), encoded.bf16.data(), static_cast<int64_t>(values.size()));
        return true;
    }
    if (profile == fireredVADQuantization::INT16) {
        encoded.type = GGML_TYPE_I16;
    } else {
        encoded.type = GGML_TYPE_I8;
        encoded.per_channel = profile == fireredVADQuantization::INT8Channel;
    }

    const size_t channel_count = encoded.per_channel ? static_cast<size_t>(source.shape.front()) : 1;
    const size_t values_per_channel = values.size() / channel_count;
    encoded.scales.resize(channel_count, 1.0f);
    if (encoded.type == GGML_TYPE_I16) {
        encoded.i16.resize(values.size());
    } else {
        encoded.i8.resize(values.size());
    }
    for (size_t channel = 0; channel < channel_count; ++channel) {
        float max_abs = 0.0f;
        const size_t start = channel * values_per_channel;
        for (size_t i = start; i < start + values_per_channel; ++i) {
            max_abs = std::max(max_abs, std::abs(values[i]));
        }
        const float max_integer = encoded.type == GGML_TYPE_I16 ? 32767.0f : 127.0f;
        const float scale = max_abs == 0.0f ? 1.0f :
            std::max(max_abs / max_integer, std::numeric_limits<float>::denorm_min());
        encoded.scales[channel] = scale;
        for (size_t i = start; i < start + values_per_channel; ++i) {
            const float quantized = std::nearbyint(values[i] / scale);
            if (encoded.type == GGML_TYPE_I16) {
                encoded.i16[i] = static_cast<int16_t>(std::clamp(quantized, -32768.0f, 32767.0f));
            } else {
                encoded.i8[i] = static_cast<int8_t>(std::clamp(quantized, -128.0f, 127.0f));
            }
        }
    }
    return true;
}

const char* profile_name(fireredVADQuantization profile) {
    switch (profile) {
        case fireredVADQuantization::FP32: return "fp32";
        case fireredVADQuantization::BF16: return "bf16";
        case fireredVADQuantization::INT16: return "int16";
        case fireredVADQuantization::INT8: return "int8";
        case fireredVADQuantization::INT8Channel: return "int8-ch";
    }
    return nullptr;
}

const char* model_basename(const std::string& type) {
    if (type == "vad") return "firered-vad";
    if (type == "stream-vad") return "firered-stream-vad";
    return "firered-aed";
}

bool write_gguf(
    const InterchangeModel& model,
    const std::filesystem::path& output,
    fireredVADQuantization profile,
    std::string* error) {
    const char* quant = profile_name(profile);
    if (!quant) {
        return fail(error, "Unknown quantization profile");
    }
    std::vector<EncodedTensor> tensors;
    tensors.reserve(model.tensors.size());
    for (const auto& item : model.tensors) {
        EncodedTensor tensor;
        if (!quantize(item.first, item.second, profile, tensor, error)) {
            return false;
        }
        tensors.push_back(std::move(tensor));
    }

    size_t context_size = ggml_tensor_overhead() * (tensors.size() + 1);
    struct ggml_init_params init = {context_size, nullptr, true};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensor_context(ggml_init(init), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    if (!tensor_context || !gguf) {
        return fail(error, "Failed to allocate GGUF writer state");
    }

    const std::string model_name = std::string(model_basename(model.model_type)) + "-" + quant;
    gguf_set_val_str(gguf.get(), "general.architecture", "firered-vad");
    gguf_set_val_str(gguf.get(), "general.name", model_name.c_str());
    gguf_set_val_str(gguf.get(), "model.version", "native-converter-1");
    gguf_set_val_str(gguf.get(), "firered.mode",
        model.model_type == "vad" ? "standard" : model.model_type == "stream-vad" ? "streaming" : "aed");
    gguf_set_val_str(gguf.get(), "firered.quantization", quant);
    gguf_set_val_u32(gguf.get(), "firered.sample_rate", 16000);
    gguf_set_val_u32(gguf.get(), "firered.frame_size_ms", 30);
    gguf_set_val_u32(gguf.get(), "firered.feature_dim", 80);
    gguf_set_arr_data(gguf.get(), "firered.cmvn_mean", GGUF_TYPE_FLOAT32, model.mean.data(), model.mean.size());
    gguf_set_arr_data(gguf.get(), "firered.cmvn_variance", GGUF_TYPE_FLOAT32, model.variance.data(), model.variance.size());

    for (auto& tensor : tensors) {
        int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
        for (size_t i = 0; i < tensor.shape.size(); ++i) {
            ne[i] = tensor.shape[tensor.shape.size() - 1 - i];
        }
        ggml_tensor* metadata_tensor = ggml_new_tensor(
            tensor_context.get(), tensor.type, static_cast<int>(tensor.shape.size()), ne);
        if (!metadata_tensor) {
            return fail(error, "Failed to allocate GGUF tensor descriptor: " + tensor.name);
        }
        ggml_set_name(metadata_tensor, tensor.name.c_str());
        gguf_add_tensor(gguf.get(), metadata_tensor);
        const void* data = tensor.type == GGML_TYPE_F32
            ? static_cast<const void*>(tensor.f32.data())
            : tensor.type == GGML_TYPE_BF16
                ? static_cast<const void*>(tensor.bf16.data())
            : tensor.type == GGML_TYPE_I16
                ? static_cast<const void*>(tensor.i16.data())
                : static_cast<const void*>(tensor.i8.data());
        gguf_set_tensor_data(gguf.get(), tensor.name.c_str(), data);
        if (profile != fireredVADQuantization::FP32 &&
            profile != fireredVADQuantization::BF16) {
            const std::string key = "quantization." + tensor.name +
                (tensor.per_channel ? ".scales" : ".scale");
            if (tensor.per_channel) {
                gguf_set_arr_data(gguf.get(), key.c_str(), GGUF_TYPE_FLOAT32,
                    tensor.scales.data(), tensor.scales.size());
            } else {
                gguf_set_val_f32(gguf.get(), key.c_str(), tensor.scales.front());
            }
        }
    }

    std::error_code ec;
    if (!output.parent_path().empty()) {
        std::filesystem::create_directories(output.parent_path(), ec);
    }
    if (ec) {
        return fail(error, "Cannot create output directory: " + ec.message());
    }
    if (std::filesystem::exists(output, ec)) {
        return fail(error, "Output already exists; refusing to overwrite: " + output.string());
    }
    if (ec) {
        return fail(error, "Cannot inspect output path: " + ec.message());
    }
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path temporary = output.string() + ".staging-" +
        std::to_string(nonce) + "-" +
        std::to_string(temporary_file_counter.fetch_add(1));
    if (!gguf_write_to_file(gguf.get(), temporary.string().c_str(), false)) {
        std::filesystem::remove(temporary, ec);
        return fail(error, "GGUF writer failed");
    }
    struct gguf_init_params validation_params = {true, nullptr};
    std::unique_ptr<gguf_context, decltype(&gguf_free)> validation(
        gguf_init_from_file(temporary.string().c_str(), validation_params), gguf_free);
    if (!validation || gguf_get_n_tensors(validation.get()) < 0 ||
        static_cast<size_t>(gguf_get_n_tensors(validation.get())) != tensors.size()) {
        std::filesystem::remove(temporary, ec);
        return fail(error, "Staged GGUF failed metadata validation");
    }
    std::filesystem::create_hard_link(temporary, output, ec);
    if (ec) {
        std::filesystem::remove(temporary);
        return fail(error, "Cannot publish converted GGUF without replacing an existing file: " +
            ec.message());
    }
    std::filesystem::remove(temporary, ec);
    if (ec) {
        std::error_code rollback_error;
        std::filesystem::remove(output, rollback_error);
        return fail(error, "Cannot remove staged GGUF: " + ec.message());
    }
    return true;
}

std::vector<std::uint8_t> read_source_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("Cannot open source file: " + path.string());
    }
    const std::streamoff size = input.tellg();
    if (size < 0 || size > 64 * 1024 * 1024) {
        throw std::runtime_error("Source file exceeds the 64 MiB limit: " + path.string());
    }
    input.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<size_t>(size));
    if (!bytes.empty()) {
        input.read(reinterpret_cast<char*>(bytes.data()), size);
    }
    if (!input) {
        throw std::runtime_error("Failed reading source file: " + path.string());
    }
    return bytes;
}

void read_kaldi_cmvn(
    const std::filesystem::path& path,
    std::vector<float>& mean,
    std::vector<float>& variance) {
    const std::vector<std::uint8_t> bytes = read_source_file(path);
    static constexpr std::array<std::uint8_t, 15> expected_header{{
        0x00, 0x42, 0x44, 0x4d, 0x20, 0x04, 0x02, 0x00,
        0x00, 0x00, 0x04, 0x51, 0x00, 0x00, 0x00,
    }};
    if (bytes.size() != 1311U ||
        !std::equal(expected_header.begin(), expected_header.end(), bytes.begin())) {
        throw std::runtime_error("Unsupported Kaldi CMVN archive header or payload size");
    }
    std::array<double, 162> stats{};
    for (std::size_t index = 0; index < stats.size(); ++index) {
        const std::uint64_t bits = safe_torch_checkpoint::read_u64_le(bytes, 15U + index * 8U);
        stats[index] = std::bit_cast<double>(bits);
        if (!std::isfinite(stats[index])) {
            throw std::runtime_error("Kaldi CMVN statistics contain NaN or infinity");
        }
    }
    const double frame_count = stats[80];
    if (frame_count <= 0.0) {
        throw std::runtime_error("Kaldi CMVN frame count must be positive");
    }
    mean.resize(80);
    variance.resize(80);
    for (std::size_t index = 0; index < 80; ++index) {
        const double current_mean = stats[index] / frame_count;
        const double current_variance =
            stats[81U + index] / frame_count - current_mean * current_mean;
        const double clamped_variance = std::max(current_variance, 1.0e-10);
        mean[index] = static_cast<float>(current_mean);
        variance[index] = static_cast<float>(clamped_variance);
        if (!std::isfinite(mean[index]) || !std::isfinite(variance[index]) ||
            variance[index] <= 0.0F) {
            throw std::runtime_error("Derived Kaldi CMVN values are invalid");
        }
    }
}

InterchangeModel read_official_checkpoint(
    const std::filesystem::path& checkpoint_path,
    const std::filesystem::path& cmvn_path) {
    const auto tensors =
        safe_torch_checkpoint::read_state_dict(checkpoint_path, "model_state_dict");
    const auto output_weight = tensors.find("out.weight");
    const auto first_lookahead = tensors.find("dfsmn.fsmn1.lookahead_filter.weight");
    if (output_weight == tensors.end() || output_weight->second.shape.size() != 2U ||
        output_weight->second.shape[1] != 256U) {
        throw std::runtime_error("PyTorch checkpoint is missing a valid FireRed output layer");
    }

    InterchangeModel model;
    if (output_weight->second.shape[0] == 3U) {
        model.model_type = "aed";
        if (first_lookahead == tensors.end()) {
            throw std::runtime_error("AED checkpoint is missing lookahead filters");
        }
    } else if (output_weight->second.shape[0] == 1U) {
        model.model_type = first_lookahead == tensors.end() ? "stream-vad" : "vad";
    } else {
        throw std::runtime_error("Unsupported FireRedVAD output class count");
    }

    for (const auto& item : tensors) {
        TensorSource source;
        source.values = item.second.values;
        source.shape.reserve(item.second.shape.size());
        for (std::size_t dimension : item.second.shape) {
            if (dimension > static_cast<std::size_t>(std::numeric_limits<int64_t>::max())) {
                throw std::runtime_error("PyTorch tensor dimension is too large: " + item.first);
            }
            source.shape.push_back(static_cast<int64_t>(dimension));
        }
        model.tensors.emplace(item.first, std::move(source));
    }
    read_kaldi_cmvn(cmvn_path, model.mean, model.variance);
    if (!validate_names(model, nullptr)) {
        throw std::runtime_error("PyTorch checkpoint does not match the selected FireRedVAD tensor manifest");
    }
    return model;
}

} // namespace

bool convert_firered_vad(
    const std::filesystem::path& manifest_path,
    const std::filesystem::path& output_path,
    fireredVADQuantization quantization,
    std::string* error) {
    InterchangeModel model;
    if (!parse_manifest(manifest_path, model, error) || !validate_names(model, error)) {
        return false;
    }
    return write_gguf(model, output_path, quantization, error);
}

bool convert_firered_vad_checkpoint(
    const std::filesystem::path& checkpoint_path,
    const std::filesystem::path& cmvn_path,
    const std::filesystem::path& output_path,
    fireredVADQuantization quantization,
    std::string* error) {
    try {
        if (checkpoint_path.extension() != ".tar") {
            return fail(error, "Expected the official model.pth.tar checkpoint");
        }
        if (output_path.extension() != ".gguf") {
            return fail(error, "FireRedVAD output path must use the .gguf extension");
        }
        InterchangeModel model = read_official_checkpoint(checkpoint_path, cmvn_path);
        return write_gguf(model, output_path, quantization, error);
    } catch (const std::exception& exception) {
        return fail(error, std::string("Native checkpoint conversion failed: ") + exception.what());
    }
}

} // namespace fireredvad
