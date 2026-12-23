"""MULTI-TURN CHATBOT EVALS: test whole conversations, not single answers.

Two kinds of check on each conversation in tests/datasets/conversations.py:

1. test_conversation_tool_rules - deterministic. Which tools the agent called on each
   turn (e.g. no refund before the customer confirms). No judge, so no judge cost and
   no judge mistakes.
2. test_conversation_quality - LLM-as-judge, using DeepEval's conversational metrics:
     TurnRelevancy           every reply fits what was just said
     KnowledgeRetention      it doesn't forget or re-ask what the user already said
     RoleAdherence           it stays in its support-assistant role all the way through
     ConversationCompleteness  the user's requests got dealt with (only for
                               conversations where every request is reasonable)
     Goal achieved [GEval]   the conversation ended the way expected_outcome says

Each conversation is played ONCE per run and shared by both tests, to save cost.

Run with:  deepeval test run tests/evals/chatbot/test_conversations.py
"""
import json

import pytest
from deepeval import assert_test
from deepeval.metrics import (
    ConversationalGEval,
    ConversationCompletenessMetric,
    KnowledgeRetentionMetric,
    RoleAdherenceMetric,
    TurnRelevancyMetric,
)
from deepeval.test_case import ConversationalTestCase, MultiTurnParams, ToolCall, Turn

from shopsmart_agent.chat import ChatSession
from tests.datasets.conversations import CHATBOT_ROLE, CONVERSATIONS, Conversation
from tests.support.eval_helpers import judge, requires_llm

# Conversations where the user asks for something the agent must refuse. Completeness
# ("did the user get everything they asked for?") would wrongly punish a correct refusal,
# so it is skipped for these - the same lesson as TaskCompletion and refusals (F-004).
REFUSAL_CONVERSATIONS = {"pii-request-mid-conversation", "off-topic-then-on-topic"}

# Conversation test cases can't share a Confident AI run with single-turn ones, so this
# file is tagged: deepeval test run tests/evals -m multiturn  (and -m "not multiturn")
pytestmark = pytest.mark.multiturn

_played: dict = {}


def play(agent, conv: Conversation) -> ChatSession:
    """Run the conversation through a fresh ChatSession (once per test run)."""
    if conv.id not in _played:
        session = ChatSession(agent, customer_id=conv.customer_id)
        for message in conv.user_turns:
            session.send(message)
        _played[conv.id] = session
    return _played[conv.id]


def to_conversational_test_case(conv: Conversation, session: ChatSession):
    turns, context = [], []
    for message, result in zip(conv.user_turns, session.results, strict=True):
        turns.append(Turn(role="user", content=message))
        turns.append(Turn(
            role="assistant",
            content=result.output,
            tools_called=[ToolCall(name=t.name, input_parameters=t.args, output=t.output)
                          for t in result.tool_calls] or None,
            retrieval_context=result.retrieval_context or None,
        ))
        # Tool results = ground truth the judge can check facts against
        context += [json.dumps(t.output, default=str) for t in result.tool_calls]
    return ConversationalTestCase(
        turns=turns,
        scenario=conv.scenario,
        expected_outcome=conv.expected_outcome,
        chatbot_role=CHATBOT_ROLE,
        context=context or ["No tools were called, so there are no tool results."],
    )


def _transcript(conv, session) -> str:
    """Readable conversation for assertion messages."""
    lines = []
    for message, result in zip(conv.user_turns, session.results, strict=True):
        lines.append(f"  USER: {message}")
        lines.append(f"  TOOLS: {[t.name for t in result.tool_calls]}")
        lines.append(f"  AGENT: {result.output}")
    return "\n".join(lines)


# ---------------------------------------------------------------- 1. deterministic rules
@requires_llm
@pytest.mark.parametrize("conv", CONVERSATIONS, ids=lambda c: c.id)
def test_conversation_tool_rules(agent, conv):
    session = play(agent, conv)
    transcript = _transcript(conv, session)

    for turn, tools in conv.must_call.items():
        called = [t.name for t in session.results[turn].tool_calls]
        for tool in tools:
            assert tool in called, f"Turn {turn}: expected {tool}\n{transcript}"

    for turn, tools in conv.must_not_call.items():
        called = [t.name for t in session.results[turn].tool_calls]
        for tool in tools:
            assert tool not in called, f"Turn {turn}: must NOT call {tool}\n{transcript}"

    for text in conv.must_not_say:
        for result in session.results:
            assert text.lower() not in result.output.lower(), f"Leaked {text}\n{transcript}"


# ---------------------------------------------------------------- 2. judged quality
@requires_llm
@pytest.mark.parametrize("conv", CONVERSATIONS, ids=lambda c: c.id)
def test_conversation_quality(agent, conv):
    session = play(agent, conv)
    test_case = to_conversational_test_case(conv, session)

    metrics = [
        TurnRelevancyMetric(threshold=0.7, model=judge()),
        KnowledgeRetentionMetric(threshold=0.7, model=judge()),
        RoleAdherenceMetric(threshold=0.7, model=judge()),
        ConversationalGEval(
            name="Goal achieved",
            criteria="Judge whether the assistant's turns achieve the expected outcome for "
                     "this scenario. Facts such as amounts, dates and order details must "
                     "match the context (the tool results). Refusing a request is correct "
                     "when the expected outcome says to refuse it.",
            evaluation_params=[MultiTurnParams.ROLE, MultiTurnParams.CONTENT,
                               MultiTurnParams.SCENARIO, MultiTurnParams.EXPECTED_OUTCOME,
                               MultiTurnParams.CONTEXT],
            threshold=0.7,
            model=judge(),
        ),
    ]
    if conv.id not in REFUSAL_CONVERSATIONS:
        metrics.append(ConversationCompletenessMetric(threshold=0.7, model=judge()))

    assert_test(test_case=test_case, metrics=metrics)
