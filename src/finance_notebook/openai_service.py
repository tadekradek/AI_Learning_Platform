from dataclasses import dataclass

from openai import OpenAI

from finance_notebook.database import ChatEntry, Topic


@dataclass(frozen=True)
class ModelReply:
    answer: str
    input_tokens: int | None
    output_tokens: int | None


def default_instructions(topic_path: list[Topic]) -> str:
    path_text = " / ".join(topic.name for topic in topic_path)
    return (
        "You are an assistant in a personal finance, mathematics, and economics "
        "learning notebook. The user's current topic is: "
        f"{path_text}. The topic page is currently a placeholder with no additional "
        "topic-specific notes or reference material. Be clear about uncertainty and "
        "do not imply that placeholder content contains facts it does not have."
    )


def create_reply(
    api_key: str,
    model: str,
    max_output_tokens: int,
    topic_path: list[Topic],
    history: list[ChatEntry],
    question: str,
    instructions: str | None = None,
) -> ModelReply:
    if instructions is None:
        instructions = default_instructions(topic_path)

    conversation = []
    for entry in history:
        conversation.append(f"User: {entry.question}\nAssistant: {entry.answer}")
    conversation.append(f"User: {question}")

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=model,
        instructions=instructions,
        input="\n\n".join(conversation),
        max_output_tokens=max_output_tokens,
    )
    usage = response.usage
    return ModelReply(
        answer=response.output_text,
        input_tokens=usage.input_tokens if usage is not None else None,
        output_tokens=usage.output_tokens if usage is not None else None,
    )
