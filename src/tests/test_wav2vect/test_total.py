"""
Full end-to-end pipeline test using a real ATC audio file.
This test loads the MP3 included in this folder, runs the complete
ATCTranscriptor pipeline, and writes the results to a text file next to this script.

This test is intentionally NOT split into tiny functions — the goal is to
exercise the full chain (load → encode → decode) with real audio data.
Run with:
    pytest test_total.py -s
"""

import os
import datetime

import numpy as np
import pytest
import torch

from joint_embedding_voice2traj.model.wav2vect import ATCEncoder, ATCDecoder, ATCTranscriptor

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

THIS_DIR   = os.path.dirname(os.path.abspath(__file__))
AUDIO_FILE = os.path.join(THIS_DIR, "test_voice_features-koak_app_20260205_025019.mp3")
OUTPUT_TXT = os.path.join(THIS_DIR, "test_total_results.txt")

HIDDEN_DIM = 1024


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _write_results(lines: list[str]) -> None:
    """Append result lines to the output text file."""
    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def encoder():
    """ATCEncoder instance — loaded once for the whole module."""
    return ATCEncoder(output_hidden_states=False)


@pytest.fixture(scope="module")
def decoder(encoder):
    """ATCDecoder reusing the encoder's pretrained model weights."""
    return ATCDecoder(use_lm=False, model=encoder.model)


@pytest.fixture(scope="module")
def transcriptor():
    """ATCTranscriptor instance — loaded once for the whole module."""
    return ATCTranscriptor(use_lm=False, output_hidden_states=False)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_audio_file_exists():
    """The test MP3 file must be present in the test directory."""
    assert os.path.isfile(AUDIO_FILE), (
        f"Audio file not found: {AUDIO_FILE}\n"
        "Make sure 'test_voice_features-koak_app_20260205_025019.mp3' "
        "is in the test_wav2vect/ folder."
    )
    print(f">>> Audio file found: {os.path.basename(AUDIO_FILE)}")


def test_full_pipeline_with_real_audio(encoder, decoder, transcriptor):
    """
    Full pipeline test:
      1. Load the real MP3 audio file.
      2. Run ATCEncoder to obtain a representation.
      3. Run ATCDecoder to obtain a transcription.
      4. Run the combined ATCTranscriptor.forward() for cross-check.
      5. Validate shapes and types.
      6. Write a results summary to test_total_results.txt.
    """
    print("=" * 60)
    print("Testing Full ATC Pipeline — Real Audio File")
    print("=" * 60)

    results: list[str] = [
        "=" * 60,
        "ATC Full Pipeline Test Results",
        f"Run date : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Audio    : {os.path.basename(AUDIO_FILE)}",
        "=" * 60,
        "",
    ]

    # ------------------------------------------------------------------
    # Step 1: Encoder
    # ------------------------------------------------------------------
    enc_output = encoder.encode(audio_path=AUDIO_FILE)

    rep = enc_output["representation"]
    assert isinstance(rep, torch.Tensor)
    assert rep.ndim == 3,           f"Expected 3-D representation, got {rep.ndim}-D"
    assert rep.shape[0] == 1,       f"Batch dim must be 1, got {rep.shape[0]}"
    assert rep.shape[2] == HIDDEN_DIM, f"Hidden dim must be {HIDDEN_DIM}, got {rep.shape[2]}"
    assert torch.isfinite(rep).all(), "Representation contains NaN or Inf"

    results += [
        "[Encoder]",
        f"  Representation shape : {tuple(rep.shape)}",
        f"  Mean value           : {rep.mean().item():.6f}",
        f"  Std  value           : {rep.std().item():.6f}",
        f"  Min  value           : {rep.min().item():.6f}",
        f"  Max  value           : {rep.max().item():.6f}",
        "",
    ]
    print(f">>> Encoder representation shape: {rep.shape}")

    # ------------------------------------------------------------------
    # Step 2: Decoder (from encoder representation)
    # ------------------------------------------------------------------
    transcription_dec = decoder.decode(rep)

    assert isinstance(transcription_dec, str), (
        f"Decoder must return str for single sample, got {type(transcription_dec)}"
    )

    results += [
        "[Decoder — from encoder representation]",
        f"  Transcription : '{transcription_dec}'",
        "",
    ]
    print(f">>> Decoder transcription: '{transcription_dec}'")

    # ------------------------------------------------------------------
    # Step 3: Combined ATCTranscriptor (independent forward pass)
    # ------------------------------------------------------------------
    full_output = transcriptor.forward(
        audio_path=AUDIO_FILE,
        return_representation=True,
    )

    assert isinstance(full_output, dict)
    assert "text" in full_output
    assert "representation" in full_output

    transcription_full = full_output["text"]
    rep_full = full_output["representation"]

    assert isinstance(transcription_full, str)
    assert rep_full.ndim == 3
    assert rep_full.shape[0] == 1
    assert rep_full.shape[2] == HIDDEN_DIM
    assert torch.isfinite(rep_full).all()

    # Both paths (encoder+decoder separately vs. transcriptor) must agree
    # on the representation shape (same audio → same T)
    assert rep.shape == rep_full.shape, (
        f"Shape mismatch: encoder={rep.shape}, transcriptor={rep_full.shape}"
    )

    results += [
        "[ATCTranscriptor — combined forward]",
        f"  Transcription        : '{transcription_full}'",
        f"  Representation shape : {tuple(rep_full.shape)}",
        "",
        "[Consistency check]",
        f"  Encoder path shape   : {tuple(rep.shape)}",
        f"  Transcriptor shape   : {tuple(rep_full.shape)}",
        f"  Shapes match         : {rep.shape == rep_full.shape}",
        "",
    ]
    print(f">>> ATCTranscriptor transcription: '{transcription_full}'")
    print(f">>> Representation shape (transcriptor): {rep_full.shape}")

    # ------------------------------------------------------------------
    # Write results file
    # ------------------------------------------------------------------
    results.append("All assertions passed.")
    _write_results(results)

    print(f">>> Results written to: {OUTPUT_TXT}")
    print()




if __name__ == "__main__":
    test_audio_file_exists()
    test_full_pipeline_with_real_audio()
    print("All full pipeline tests passed!")