"""Unit tests for confidence-service pure-logic. Run inside the confidence-service image."""
import main


def test_refusal_detected():
    assert main._is_refusal("The provided documents do not contain this information.")
    assert main._is_refusal("I could not find that in the docs")
    assert main._is_refusal("There is no specific information about this")


def test_non_refusal():
    assert not main._is_refusal("The VPN reset procedure is to restart the client.")


def test_weights_include_groundedness():
    assert "groundedness" in main.WEIGHTS
    assert abs(sum(main.WEIGHTS.values()) - 1.0) < 1e-6


def test_groundedness_helper_exists():
    assert callable(main._groundedness)
