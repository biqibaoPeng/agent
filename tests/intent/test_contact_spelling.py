"""An English spelling repair can ask for consent. It never supplies consent."""

import pytest

from benchmarks.service.check_handoff_consent import cases
from echomind.intent.recognizer import IntentRecognizer
from echomind.intent.recovery import _spelling_contact


@pytest.mark.parametrize(
    "text",
    [
        "I don't know how to speek to someone",
        "Can I talk tyo a person?",
        "Please direct tome somebody",
        "I do not understand anything you say, can I speak to ann agent?",
        "I don't know what to do to cotnact an operator.",
        "could I speak with a liveagent",
        "I need to speak to a liive assistant",
        "I don't know how to talk to an agnet",
        "Can you help me chat wtih someone",
        "I don't understand how to talk with an asistant",
    ],
)
@pytest.mark.asyncio
async def test_contact_proposal_is_local_and_needs_confirmation(text):
    assert _spelling_contact(text)
    recognizer = IntentRecognizer("", intent_strategy="retrieval")
    assert not recognizer.permits_handoff(text)
    assert recognizer.priority_intent(text).value == "escalation"
    out = await recognizer.recognize(text)
    assert out.intent.value == "escalation" and out.confidence < 1
    assert not recognizer.permits_handoff(text)


@pytest.mark.parametrize(
    "text",
    [
        "No, please do not speak tyo a representative",
        "Don't connect me to a humanagent",
        "I don't know how to avoid talking to an operator",
        "She told me to speak tyo an agent",
        "Can I contact a realestate agent?",
        "How much does it cost to reach a liveagent?",
        "Ask the virtualassistant for me",
        "I need an insurance agent, can I speak tyo an agent?",
        "I want to speak tyo a courier",
        "I spoke to a humanagent yesterday",
        "Contact a liveagent later",
        "Translate 'talk tyo someone'",
        "Connect me to an automated assistant",
        "I don't know how to get a refund",
        "I don't know how to not speak tyo a person",
        "Talk no agent",
        "I need an accountant to do my tax return",
        "a" * 300 + " I want to talk tyo someone",
        "请告诉我怎么转人工",
    ],
)
def test_role_boundaries_and_refusal_veto_spelling(text):
    assert not _spelling_contact(text)


def test_existing_authorization_and_refusal_suites_do_not_gain_a_spelling_shortcut():
    for focus in (True, False):
        for group in cases(focus).values():
            assert all(not _spelling_contact(text) for text in group)
