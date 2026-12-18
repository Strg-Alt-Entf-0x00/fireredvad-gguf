#include "fireredvad/converter.h"
#include "fireredvad/firered_vad.h"

#include "ggml.h"
#include "gguf.h"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::vector<std::pair<std::string, std::vector<int64_t>>> make_tensors(
    int classes, bool lookahead);

static void append_u16_le(std::vector<std::uint8_t>& bytes, std::uint16_t value) {
    bytes.push_back(static_cast<std::uint8_t>(value & 0xffU));
    bytes.push_back(static_cast<std::uint8_t>(value >> 8U));
}

static void append_u32_le(std::vector<std::uint8_t>& bytes, std::uint32_t value) {
    for (unsigned int shift = 0; shift < 32; shift += 8) {
        bytes.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
}

static std::uint32_t fixture_crc32(const std::vector<std::uint8_t>& bytes) {
    std::uint32_t crc = 0xffffffffU;
    for (const std::uint8_t byte : bytes) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit) {
            const std::uint32_t mask = 0U - (crc & 1U);
            crc = (crc >> 1U) ^ (0xedb88320U & mask);
        }
    }
    return ~crc;
}

static void pickle_string(std::vector<std::uint8_t>& pickle, const std::string& value) {
    pickle.push_back('X');
    append_u32_le(pickle, static_cast<std::uint32_t>(value.size()));
    pickle.insert(pickle.end(), value.begin(), value.end());
}

static void pickle_global(
    std::vector<std::uint8_t>& pickle, const char* module, const char* name) {
    pickle.push_back('c');
    pickle.insert(pickle.end(), module, module + std::strlen(module));
    pickle.push_back('\n');
    pickle.insert(pickle.end(), name, name + std::strlen(name));
    pickle.push_back('\n');
}

static void pickle_int(std::vector<std::uint8_t>& pickle, std::uint32_t value) {
    pickle.push_back('J');
    append_u32_le(pickle, value);
}

static void pickle_tuple(
    std::vector<std::uint8_t>& pickle, const std::vector<std::size_t>& values) {
    pickle.push_back('(');
    for (std::size_t value : values) pickle_int(pickle, static_cast<std::uint32_t>(value));
    pickle.push_back('t');
}

static std::vector<std::uint8_t> make_torch_pickle(
    const std::vector<std::pair<std::string, std::vector<int64_t>>>& tensors,
    std::vector<std::vector<std::uint8_t>>& storages) {
    std::vector<std::uint8_t> pickle{0x80U, 0x02U, '}', 'X'};
    append_u32_le(pickle, 16U);
    const std::string root_key = "model_state_dict";
    pickle.insert(pickle.end(), root_key.begin(), root_key.end());
    pickle.push_back('}');
    for (std::size_t tensor_index = 0; tensor_index < tensors.size(); ++tensor_index) {
        const auto& [name, shape] = tensors[tensor_index];
        pickle_string(pickle, name);
        pickle_global(pickle, "torch._utils", "_rebuild_tensor_v2");
        pickle.push_back('(');
        pickle.push_back('(');
        pickle_string(pickle, "storage");
        pickle_global(pickle, "torch", "FloatStorage");
        const std::string storage_key = std::to_string(tensor_index);
        pickle_string(pickle, storage_key);
        pickle_string(pickle, "cpu");
        std::size_t element_count = 1;
        std::vector<std::size_t> dimensions;
        for (int64_t dimension : shape) {
            dimensions.push_back(static_cast<std::size_t>(dimension));
            element_count *= static_cast<std::size_t>(dimension);
        }
        pickle_int(pickle, static_cast<std::uint32_t>(element_count));
        pickle.push_back('t');
        pickle.push_back('Q');
        pickle_int(pickle, 0U);
        pickle_tuple(pickle, dimensions);
        std::vector<std::size_t> strides(dimensions.size(), 1U);
        for (std::size_t axis = dimensions.size(); axis > 1U; --axis) {
            strides[axis - 2U] = strides[axis - 1U] * dimensions[axis - 1U];
        }
        pickle_tuple(pickle, strides);
        pickle.push_back(0x89U);
        pickle_global(pickle, "collections", "OrderedDict");
        pickle.push_back(')');
        pickle.push_back('R');
        pickle.push_back('t');
        pickle.push_back('R');
        pickle.push_back('s');

        std::vector<std::uint8_t> payload;
        payload.reserve(element_count * sizeof(float));
        for (std::size_t element = 0; element < element_count; ++element) {
            append_u32_le(payload, std::bit_cast<std::uint32_t>(0.125F));
        }
        storages.push_back(std::move(payload));
    }
    pickle.push_back('s');
    pickle_string(pickle, "args");
    pickle_global(pickle, "argparse", "Namespace");
    pickle.push_back(')');
    pickle.push_back(0x81U);
    pickle.push_back('}');
    pickle.push_back('b');
    pickle.push_back('s');
    pickle.push_back('.');
    return pickle;
}

static std::vector<std::uint8_t> make_stored_zip(
    const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& files) {
    struct Entry {
        std::string name;
        std::vector<std::uint8_t> data;
        std::uint32_t crc = 0;
        std::uint32_t local_offset = 0;
    };
    std::vector<Entry> entries;
    for (const auto& file : files) {
        entries.push_back({file.first, file.second, fixture_crc32(file.second), 0});
    }
    std::vector<std::uint8_t> archive;
    for (Entry& entry : entries) {
        entry.local_offset = static_cast<std::uint32_t>(archive.size());
        append_u32_le(archive, 0x04034b50U);
        append_u16_le(archive, 20U);
        append_u16_le(archive, 0U);
        append_u16_le(archive, 0U);
        append_u16_le(archive, 0U);
        append_u16_le(archive, 0U);
        append_u32_le(archive, entry.crc);
        append_u32_le(archive, static_cast<std::uint32_t>(entry.data.size()));
        append_u32_le(archive, static_cast<std::uint32_t>(entry.data.size()));
        append_u16_le(archive, static_cast<std::uint16_t>(entry.name.size()));
        append_u16_le(archive, 0U);
        archive.insert(archive.end(), entry.name.begin(), entry.name.end());
        archive.insert(archive.end(), entry.data.begin(), entry.data.end());
    }
    const std::uint32_t directory_offset = static_cast<std::uint32_t>(archive.size());
    for (const Entry& entry : entries) {
        append_u32_le(archive, 0x02014b50U);
        append_u16_le(archive, 20U);
        append_u16_le(archive, 20U);
        append_u16_le(archive, 0U);
        append_u16_le(archive, 0U);
        append_u16_le(archive, 0U);
        append_u16_le(archive, 0U);
        append_u32_le(archive, entry.crc);
        append_u32_le(archive, static_cast<std::uint32_t>(entry.data.size()));
        append_u32_le(archive, static_cast<std::uint32_t>(entry.data.size()));
        append_u16_le(archive, static_cast<std::uint16_t>(entry.name.size()));
        append_u16_le(archive, 0U);
        append_u16_le(archive, 0U);
        append_u16_le(archive, 0U);
        append_u16_le(archive, 0U);
        append_u32_le(archive, 0U);
        append_u32_le(archive, entry.local_offset);
        archive.insert(archive.end(), entry.name.begin(), entry.name.end());
    }
    const std::uint32_t directory_size =
        static_cast<std::uint32_t>(archive.size()) - directory_offset;
    append_u32_le(archive, 0x06054b50U);
    append_u16_le(archive, 0U);
    append_u16_le(archive, 0U);
    append_u16_le(archive, static_cast<std::uint16_t>(entries.size()));
    append_u16_le(archive, static_cast<std::uint16_t>(entries.size()));
    append_u32_le(archive, directory_size);
    append_u32_le(archive, directory_offset);
    append_u16_le(archive, 0U);
    return archive;
}

static bool write_torch_fixture(const fs::path& directory) {
    fs::create_directories(directory);
    const auto tensors = make_tensors(1, true);
    std::vector<std::vector<std::uint8_t>> storages;
    const std::vector<std::uint8_t> pickle = make_torch_pickle(tensors, storages);
    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> files;
    files.emplace_back("fixture/data.pkl", pickle);
    files.emplace_back("fixture/byteorder", std::vector<std::uint8_t>{'l','i','t','t','l','e'});
    files.emplace_back("fixture/version", std::vector<std::uint8_t>{'3','\n'});
    for (std::size_t index = 0; index < storages.size(); ++index) {
        files.emplace_back("fixture/data/" + std::to_string(index), std::move(storages[index]));
    }
    const auto zip = make_stored_zip(files);
    std::ofstream checkpoint(directory / "model.pth.tar", std::ios::binary);
    checkpoint.write(reinterpret_cast<const char*>(zip.data()),
                     static_cast<std::streamsize>(zip.size()));
    if (!checkpoint) return false;

    std::vector<std::uint8_t> cmvn(15U, 0U);
    const std::array<std::uint8_t, 15> header{{
        0x00, 0x42, 0x44, 0x4d, 0x20, 0x04, 0x02, 0x00,
        0x00, 0x00, 0x04, 0x51, 0x00, 0x00, 0x00,
    }};
    std::copy(header.begin(), header.end(), cmvn.begin());
    for (std::size_t index = 0; index < 162U; ++index) {
        const double value = index == 80U ? 1.0 : (index >= 81U ? 1.0 : 0.0);
        const std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
        for (unsigned int shift = 0; shift < 64; shift += 8) {
            cmvn.push_back(static_cast<std::uint8_t>((bits >> shift) & 0xffU));
        }
    }
    std::ofstream cmvn_file(directory / "cmvn.ark", std::ios::binary);
    cmvn_file.write(reinterpret_cast<const char*>(cmvn.data()),
                    static_cast<std::streamsize>(cmvn.size()));
    return static_cast<bool>(cmvn_file);
}

static void add_tensor(std::vector<std::pair<std::string, std::vector<int64_t>>>& tensors,
    const std::string& name, std::vector<int64_t> shape) {
    tensors.emplace_back(name, std::move(shape));
}

static std::vector<std::pair<std::string, std::vector<int64_t>>> make_tensors(
    int classes, bool lookahead) {
    std::vector<std::pair<std::string, std::vector<int64_t>>> tensors;
    add_tensor(tensors, "dfsmn.fc1.0.weight", {256, 80});
    add_tensor(tensors, "dfsmn.fc1.0.bias", {256});
    add_tensor(tensors, "dfsmn.fc2.0.weight", {128, 256});
    add_tensor(tensors, "dfsmn.fc2.0.bias", {128});
    add_tensor(tensors, "dfsmn.fsmn1.lookback_filter.weight", {128, 1, 2});
    if (lookahead) add_tensor(tensors, "dfsmn.fsmn1.lookahead_filter.weight", {128, 1, 2});
    for (int i = 0; i < 7; ++i) {
        const std::string block = "dfsmn.fsmns." + std::to_string(i) + ".";
        add_tensor(tensors, block + "fc1.0.weight", {256, 128});
        add_tensor(tensors, block + "fc1.0.bias", {256});
        add_tensor(tensors, block + "fc2.weight", {128, 256});
        add_tensor(tensors, block + "fsmn.lookback_filter.weight", {128, 1, 2});
        if (lookahead) add_tensor(tensors, block + "fsmn.lookahead_filter.weight", {128, 1, 2});
    }
    add_tensor(tensors, "dfsmn.dnns.0.weight", {256, 128});
    add_tensor(tensors, "dfsmn.dnns.0.bias", {256});
    add_tensor(tensors, "out.weight", {classes, 256});
    add_tensor(tensors, "out.bias", {classes});
    return tensors;
}

static bool create_fixture(const fs::path& directory, const std::string& model) {
    fs::create_directories(directory / "tensors");
    const bool lookahead = model != "stream-vad";
    const int classes = model == "aed" ? 3 : 1;
    const auto tensors = make_tensors(classes, lookahead);
    std::ofstream manifest(directory / "model.frvad");
    manifest << "FIREREDVAD_SAFE 1\nmodel " << model << "\n";
    manifest << "cmvn_mean";
    for (int i = 0; i < 80; ++i) manifest << " 0";
    manifest << "\ncmvn_variance";
    for (int i = 0; i < 80; ++i) manifest << " 1";
    manifest << '\n';
    for (size_t t = 0; t < tensors.size(); ++t) {
        const auto& [name, shape] = tensors[t];
        const std::string file_name = "tensors/" + std::to_string(t) + ".f32";
        size_t count = 1;
        for (int64_t dim : shape) count *= static_cast<size_t>(dim);
        std::vector<float> values(count, 0.125f);
        if (name.find("lookahead") != std::string::npos) {
            for (size_t i = 0; i < count; ++i) values[i] = static_cast<float>(i + 1);
        }
        std::ofstream payload(directory / file_name, std::ios::binary);
        payload.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(float)));
        manifest << "tensor " << name << ' ' << shape.size();
        for (int64_t dim : shape) manifest << ' ' << dim;
        manifest << ' ' << file_name << '\n';
        if (!payload) return false;
    }
    return static_cast<bool>(manifest);
}

static bool check_profile(
    const fs::path& file,
    const std::string& model,
    const char* quantization,
    firered::fireredVADQuantization profile) {
    struct gguf_init_params params = {true, nullptr};
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
        gguf_init_from_file(file.string().c_str(), params), gguf_free);
    if (!gguf || (gguf_get_n_tensors(gguf.get()) != 45 &&
        gguf_get_n_tensors(gguf.get()) != 37)) {
        return false;
    }
    const char* expected_mode = model == "vad" ? "standard" : model == "stream-vad" ? "streaming" : "aed";
    const int64_t mode_key = gguf_find_key(gguf.get(), "firered.mode");
    const int64_t quant_key = gguf_find_key(gguf.get(), "firered.quantization");
    const int64_t architecture_key = gguf_find_key(gguf.get(), "general.architecture");
    if (mode_key < 0 || quant_key < 0 || architecture_key < 0 ||
        std::string(gguf_get_val_str(gguf.get(), mode_key)) != expected_mode ||
        std::string(gguf_get_val_str(gguf.get(), quant_key)) != quantization ||
        std::string(gguf_get_val_str(gguf.get(), architecture_key)) != "firered-vad") {
        return false;
    }
    const int64_t index = gguf_find_tensor(gguf.get(), "dfsmn.fc1.0.weight");
    if (index < 0) return false;
    const ggml_type expected = profile == firered::fireredVADQuantization::FP32 ? GGML_TYPE_F32 :
        profile == firered::fireredVADQuantization::BF16 ? GGML_TYPE_BF16 :
        profile == firered::fireredVADQuantization::INT16 ? GGML_TYPE_I16 : GGML_TYPE_I8;
    if (gguf_get_tensor_type(gguf.get(), index) != expected) return false;
    if (profile == firered::fireredVADQuantization::FP32) {
        const int64_t lookahead = gguf_find_tensor(gguf.get(), "dfsmn.fsmn1.lookahead_filter.weight");
        if (lookahead >= 0) {
            std::ifstream source(file, std::ios::binary);
            source.seekg(static_cast<std::streamoff>(gguf_get_data_offset(gguf.get()) +
                gguf_get_tensor_offset(gguf.get(), lookahead)));
            std::array<float, 4> values = {};
            source.read(reinterpret_cast<char*>(values.data()), sizeof(values));
            if (!source || values != std::array<float, 4>{2.0f, 1.0f, 4.0f, 3.0f}) return false;
        }
    }
    if (profile == firered::fireredVADQuantization::FP32 ||
        profile == firered::fireredVADQuantization::BF16) {
        if (gguf_find_key(gguf.get(), "quantization.dfsmn.fc1.0.weight.scale") >= 0) return false;
    } else {
        const char* key = profile == firered::fireredVADQuantization::INT8Channel
            ? "quantization.dfsmn.fc1.0.weight.scales"
            : "quantization.dfsmn.fc1.0.weight.scale";
        const int64_t scale = gguf_find_key(gguf.get(), key);
        if (scale < 0) return false;
        if (profile == firered::fireredVADQuantization::INT8Channel &&
            (gguf_get_kv_type(gguf.get(), scale) != GGUF_TYPE_ARRAY ||
             gguf_get_arr_type(gguf.get(), scale) != GGUF_TYPE_FLOAT32 ||
             gguf_get_arr_n(gguf.get(), scale) != 256)) return false;
    }
    const int64_t mean = gguf_find_key(gguf.get(), "firered.cmvn_mean");
    const int64_t variance = gguf_find_key(gguf.get(), "firered.cmvn_variance");
    return mean >= 0 && variance >= 0 &&
        gguf_get_arr_n(gguf.get(), mean) == 80 && gguf_get_arr_n(gguf.get(), variance) == 80;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const fs::path root(argv[1]);
    fs::remove_all(root);
    const std::array<std::pair<const char*, firered::fireredVADQuantization>, 5> profiles = {{
        {"fp32", firered::fireredVADQuantization::FP32},
        {"bf16", firered::fireredVADQuantization::BF16},
        {"int16", firered::fireredVADQuantization::INT16},
        {"int8", firered::fireredVADQuantization::INT8},
        {"int8-ch", firered::fireredVADQuantization::INT8Channel},
    }};
    const std::array<std::string, 3> models = {"vad", "stream-vad", "aed"};
    for (const auto& model : models) {
        const fs::path input_dir = root / model;
        if (!create_fixture(input_dir, model)) return 3;
        for (const auto& profile : profiles) {
            const std::string prefix = model == "vad" ? "firered-vad" :
                model == "stream-vad" ? "firered-stream-vad" : "firered-aed";
            const fs::path output = root / "out" / (prefix + "-" + profile.first + ".gguf");
            std::string error;
            if (!firered::convert_firered_vad(input_dir / "model.frvad", output, profile.second, &error)) {
                std::cerr << error << '\n';
                return 4;
            }
            if (!check_profile(output, model, profile.first, profile.second)) return 5;
            firered::fireredVADContext* context = firered::firered_vad_init(output.string().c_str());
            if (!context) {
                std::cerr << "Runtime rejected converter output " << output << ": "
                    << firered::firered_vad_get_error() << '\n';
                return 6;
            }
            firered::firered_vad_free(context);
            if (model == "vad" && std::string(profile.first) == "fp32") {
                std::ifstream original(output, std::ios::binary);
                const std::vector<char> original_bytes(
                    (std::istreambuf_iterator<char>(original)), std::istreambuf_iterator<char>());
                std::string overwrite_error;
                if (firered::convert_firered_vad(
                        input_dir / "model.frvad", output, profile.second, &overwrite_error)) {
                    return 8;
                }
                std::ifstream preserved(output, std::ios::binary);
                const std::vector<char> preserved_bytes(
                    (std::istreambuf_iterator<char>(preserved)), std::istreambuf_iterator<char>());
                if (overwrite_error.empty() || preserved_bytes != original_bytes) return 9;
            }
        }
    }
    const fs::path torch_source = root / "torch-source";
    if (!write_torch_fixture(torch_source)) return 10;
    const fs::path native_output = root / "out" / "firered-vad-native-source.gguf";
    std::string native_error;
    if (!firered::convert_firered_vad_checkpoint(
            torch_source / "model.pth.tar", torch_source / "cmvn.ark",
            native_output, firered::fireredVADQuantization::FP32, &native_error)) {
        std::cerr << "Native fixture conversion failed: " << native_error << '\n';
        return 11;
    }
    firered::fireredVADContext* native_context =
        firered::firered_vad_init(native_output.string().c_str());
    if (!native_context) {
        std::cerr << "Runtime rejected native fixture GGUF: "
                  << firered::firered_vad_get_error() << '\n';
        return 12;
    }
    firered::firered_vad_free(native_context);

    const fs::path pth = root / "unsafe.pth.tar";
    {
        std::ofstream file(pth, std::ios::binary);
        file << "not a supported interchange manifest";
    }
    std::string error;
    if (firered::convert_firered_vad(pth, root / "must-not-exist.gguf",
        firered::fireredVADQuantization::FP32, &error) ||
        error.find("checkpoint conversion API") == std::string::npos ||
        fs::exists(root / "must-not-exist.gguf")) {
        return 7;
    }
    error.clear();
    if (firered::convert_firered_vad_checkpoint(
            pth, torch_source / "cmvn.ark", root / "unsafe-direct.gguf",
            firered::fireredVADQuantization::FP32, &error) ||
        error.empty() || fs::exists(root / "unsafe-direct.gguf")) {
        return 13;
    }
    fs::remove_all(root);
    return 0;
}
