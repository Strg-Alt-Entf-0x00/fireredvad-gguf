# Changelog

Notable user-facing changes are recorded here.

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
