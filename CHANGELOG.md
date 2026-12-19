# Changelog

Notable user-facing changes are recorded here.

## [Unreleased]

### Changed

- Added an optional public `benchmarks/` target with synthetic inference timing
  and an explicit external corpus-directory interface.
- Move the Windows live-microphone check out of the installed examples and
  into an opt-in manual-test target with a pinned WASAPI dependency.

### Fixed

- Fix the installed-package consumer source path after standardizing its
  directory name.

## [1.2.0] - 2026-12-17

### Changed

- Updated the required GGML runtime from v1.2.0 to v1.3.0.
- Updated installed CMake package requirements and third-party documentation.

### Added

- Added native BF16 GGUF converter output and native loading support for BF16
  tensor storage while retaining F32 fallback behavior for unsupported backend profiles.

## [1.1.0] - 2026-12-16

### Added

- Native C++ GGUF converter for supported PyTorch checkpoints and safe manifest files.
- Installed CMake package with `fireredvad::vad` export.
- CPU and CUDA build profiles with reproducible local build, test, install, and package stages.

### Changed

- Standardized the public C++ namespace and header path as `fireredvad`.
- Standardized the CMake package, target, install prefix, documentation, and license paths.
- Updated C++ examples and package consumers to the current public API.

### Fixed

- Corrected model discovery for local builds.
- Added an external installed-package consumer test.
- Included required GGML runtime DLLs in Windows package-consumer execution.
