# wav2vect Test Suite

This directory contains unit and integration tests for the ATC speech components in
`joint_embedding_voice2traj.model.wav2vect`.

The underlying model is the pretrained
[Wav2Vec2-XLS-R-300M fine-tuned on ATC speech](https://huggingface.co/Jzuluaga/wav2vec2-xls-r-300m-en-atc-uwb-atcc-and-atcosim).
Tests focus on **API contract** (shapes, types, error handling) — no accuracy
assertions are made on the pretrained weights.

## Files Overview

1. **test_atc_encoder.py**
   - Verifies `ATCEncoder` initialisation (sampling rate, model, processor)
   - Checks representation shape `(1, T, 1024)`, dtype, finiteness, CPU placement
   - Checks that `hidden_states` are absent by default and present when requested
   - Verifies that longer audio produces more time frames
   - Tests `ValueError` on missing audio / missing sampling rate
   - Tests `ATCEncoder.to()` return value

2. **test_atc_decoder.py**
   - Verifies `ATCDecoder` initialisation
   - Checks that a single-sample tensor returns a `str`
   - Checks that an unbatched (2-D) tensor also returns a `str`
   - Checks that a batched tensor returns a `list[str]` of correct length
   - Verifies `np.ndarray` input is accepted
   - Verifies that an all-zero representation does not crash

3. **test_atc_transcriptor.py**
   - Verifies that `ATCTranscriptor` shares a single model instance between encoder and decoder
   - Checks `forward_encoder()` output shape
   - Checks `forward_decoder()` output type
   - Checks `forward()` in text-only mode (returns `str`)
   - Checks `forward(return_representation=True)` (returns `dict` with `"text"` and `"representation"`)
   - Checks `forward(return_hidden_states=True)` includes `"hidden_states"`
   - Tests `ValueError` when no audio source is provided

4. **test_total.py** — Full end-to-end integration test
   - Uses the real MP3 file `test_voice_features-koak_app_20260205_025019.mp3`
   - Runs the encoder, decoder (separately), and the combined `ATCTranscriptor`
   - Cross-checks that both paths produce identical representation shapes
   - Writes a detailed results file to `test_total_results.txt`

## Test Audio File

```
test_voice_features-koak_app_20260205_025019.mp3
```

This file must remain in this directory. `test_total.py` will fail with a clear
message if it is missing.

## Fixtures

All test files use `@pytest.fixture(scope="module")` so the model is loaded **once
per module**, not once per test function. This avoids re-downloading or re-initialising
the ~1.2 GB model on every test.

## Run Tests

From the project root:

```powershell
# Windows
.\dev\test.ps1 run-wav2vect
```

```bash
# Unix / direct pytest
uv run pytest -v -s src/tests/test_wav2vect/
```

Run a single file:

```bash
uv run pytest -v -s src/tests/test_wav2vect/test_atc_encoder.py
```

Run a single test function:

```bash
uv run pytest -v -s src/tests/test_wav2vect/test_atc_encoder.py::test_encode_representation_shape
```

> **Note:** The `-s` flag is recommended to see the printed shape and value summaries.
