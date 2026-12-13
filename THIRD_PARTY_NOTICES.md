# Third-Party Notices

The PolyForm Noncommercial License in `LICENSE` applies to original
project-specific contributions only. It does not replace third-party
copyrights or license terms.

## GGML

This project fetches GGML v1.2.0 from
<https://github.com/ggml-org/ggml>. GGML is licensed under MIT. When GGML is
fetched by this project, CMake installs the complete license text from its
source tree under `share/licenses/firered-vad/GGML`.

## FireRedVAD model

When the optional pre-converted FireRedVAD GGUF model is included in an
installation, CMake installs it with the library. It is based on
FireRedTeam/FireRedVAD,
whose upstream source repository is licensed under Apache License 2.0:
<https://github.com/FireRedTeam/FireRedVAD>. The complete Apache-2.0 license
text is installed with the model under `share/licenses/firered-vad`.
The Hugging Face card for the converted GGUF repository does not currently
declare a separate license tag; this project preserves the upstream model's
Apache-2.0 terms for the converted artifact.

The project-specific source license does not replace the model's upstream
terms. No separate upstream `NOTICE` file was present in the FireRedVAD source
repository when checked.
