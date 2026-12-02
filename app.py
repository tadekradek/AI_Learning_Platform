import json
import os
import sqlite3

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from openai import OpenAIError

from finance_notebook.black_scholes import (
    american_option_prices,
    european_option_prices,
)
from finance_notebook.database import (
    ChatEntry,
    Topic,
    create_topic,
    delete_chat_entry,
    delete_topic,
    get_history,
    get_topic_path,
    initialize_database,
    list_topics,
    save_chat_entry,
)
from finance_notebook.openai_service import create_reply, default_instructions


MODEL_OPTIONS = (
    "gpt-4o-mini",
    "gpt-5-mini",
    "gpt-5-nano",
)
BLACK_SCHOLES_THEORY_PATH = ("Black-Scholes Model", "Theory")
TOPIC_COLORS = ("#B42318", "#C65042", "#D98275", "#E8BDB7", "#F3E2DF")
ADD_BUTTON_COLOR = "#218838"


def _render_sidebar_styles(topics: list[Topic], selected_id: int | None) -> None:
    topic_by_id = {topic.id: topic for topic in topics}
    rules = [
        ".st-key-add_root_topic button {"
        f"background-color:{ADD_BUTTON_COLOR}!important;"
        "color:#fff!important;border-color:#1b702d!important;"
        "}"
        ".st-key-add_root_topic button:hover {"
        "background-color:#17692a!important;"
        "}"
        ".st-key-delete_selected_topic {"
        "position:fixed!important;bottom:1rem!important;left:1rem!important;"
        "width:18rem!important;z-index:1000!important;"
        "padding:.25rem .5rem!important;"
        "background:var(--secondary-background-color)!important;"
        "}"
        ".st-key-delete_selected_topic button {width:100%!important;}"
        "@media (min-width: 768px) {"
        ".stColumn:has(.st-key-assistant_panel) {"
        "position:sticky!important;top:.75rem!important;"
        "align-self:flex-start!important;"
        "max-height:calc(100vh - 1.5rem)!important;"
        "overflow-y:auto!important;z-index:2!important;"
        "}"
        ".st-key-assistant_panel {position:static!important;}"
        "}"
    ]
    for topic in topics:
        depth = 0
        parent_id = topic.parent_id
        while parent_id is not None and parent_id in topic_by_id:
            depth += 1
            parent_id = topic_by_id[parent_id].parent_id
        color = TOPIC_COLORS[min(depth, len(TOPIC_COLORS) - 1)]
        text_color = "#fff" if depth < 2 else "#261b19"
        selected = topic.id == selected_id
        border_color = "#000000" if selected else color
        border_width = "3px" if selected else "1px"
        rules.append(
            f".st-key-open_topic_{topic.id} button {{"
            f"background-color:{color}!important;"
            f"color:{text_color}!important;"
            f"border:{border_width} solid {border_color}!important;"
            "}"
        )
        rules.append(
            f".st-key-add_component_{topic.id} button {{"
            f"background-color:{ADD_BUTTON_COLOR}!important;"
            "color:#fff!important;border-color:#1b702d!important;"
            "}"
            f".st-key-add_component_{topic.id} button:hover {{"
            "background-color:#17692a!important;"
            "}"
        )
    st.sidebar.markdown(f"<style>{''.join(rules)}</style>", unsafe_allow_html=True)


def _save_prompt_draft(topic_id: int | None) -> None:
    if topic_id is None:
        return
    question_key = f"assistant_question_{topic_id}"
    if question_key in st.session_state:
        drafts = st.session_state.setdefault("assistant_drafts", {})
        drafts[topic_id] = st.session_state[question_key]


def _render_add_topic_form(parent_id: int | None, key_suffix: str) -> None:
    form_key = f"add_topic_form_{key_suffix}"
    is_processing = st.session_state.get("pending_assistant_request") is not None
    with st.form(form_key, clear_on_submit=True):
        name = st.text_input(
            "Component name",
            key=f"topic_name_{key_suffix}",
            disabled=is_processing,
        )
        submitted = st.form_submit_button(
            "Create component",
            disabled=is_processing,
        )
        if submitted:
            try:
                topic = create_topic(name, parent_id)
            except ValueError as error:
                st.error(str(error))
            else:
                _save_prompt_draft(st.session_state.get("selected_topic_id"))
                st.session_state.pop("adding_topic_under", None)
                st.session_state.pop("show_root_topic_form", None)
                st.session_state.pop("confirm_delete_topic_id", None)
                st.session_state["selected_topic_id"] = topic.id
                st.rerun()


def _render_topic_tree(
    topics: list[Topic],
    expanded_topic_ids: set[int],
    parent_id: int | None = None,
    depth: int = 0,
    ancestors_have_siblings: tuple[bool, ...] = (),
) -> None:
    children = [topic for topic in topics if topic.parent_id == parent_id]
    is_processing = st.session_state.get("pending_assistant_request") is not None
    for index, topic in enumerate(children):
        is_last = index == len(children) - 1
        selected = st.session_state.get("selected_topic_id") == topic.id
        has_children = any(child.parent_id == topic.id for child in topics)
        collapsed_topic_ids = st.session_state.get("collapsed_topic_ids", set())
        is_expanded = topic.id in expanded_topic_ids
        connector = ""
        if depth:
            connector = "".join(
                "│   " if has_later_sibling else "    "
                for has_later_sibling in ancestors_have_siblings
            )
            connector += "└── " if is_last else "├── "
        disclosure = ""
        if has_children:
            disclosure = "▾ " if is_expanded else "▸ "
        topic_label = f"{disclosure}{connector}{topic.name}"
        label = f"**{topic_label}**" if selected else topic_label
        if depth:
            _, topic_column = st.sidebar.columns([min(depth * 0.14, 0.7), 1])
            with topic_column:
                clicked = st.button(
                    label,
                    key=f"open_topic_{topic.id}",
                    type="primary" if selected else "secondary",
                    use_container_width=True,
                    disabled=is_processing,
                )
        else:
            clicked = st.sidebar.button(
                label,
                key=f"open_topic_{topic.id}",
                type="primary" if selected else "secondary",
                use_container_width=True,
                disabled=is_processing,
            )

        if clicked:
            if selected and has_children:
                collapsed = set(collapsed_topic_ids)
                if topic.id in collapsed:
                    collapsed.remove(topic.id)
                else:
                    collapsed.add(topic.id)
                st.session_state["collapsed_topic_ids"] = collapsed
            else:
                _save_prompt_draft(st.session_state.get("selected_topic_id"))
                st.session_state["selected_topic_id"] = topic.id
                collapsed = set(collapsed_topic_ids)
                for path_topic in get_topic_path(topic.id):
                    collapsed.discard(path_topic.id)
                st.session_state["collapsed_topic_ids"] = collapsed
                st.session_state.pop("adding_topic_under", None)
                st.session_state.pop("show_root_topic_form", None)
                st.session_state.pop("confirm_delete_topic_id", None)
            st.rerun()

        if topic.id in expanded_topic_ids:
            _render_topic_tree(
                topics,
                expanded_topic_ids,
                topic.id,
                depth + 1,
                ancestors_have_siblings + (not is_last,),
            )
        if st.session_state.get("selected_topic_id") == topic.id:
            if st.sidebar.button(
                f"+ Add component under {topic.name}",
                key=f"add_component_{topic.id}",
                use_container_width=True,
                disabled=is_processing,
            ):
                st.session_state["adding_topic_under"] = topic.id
                st.session_state.pop("confirm_delete_topic_id", None)
            if st.session_state.get("adding_topic_under") == topic.id:
                _render_add_topic_form(topic.id, str(topic.id))
            st.sidebar.markdown(
                '<div style="height: 1rem;"></div>',
                unsafe_allow_html=True,
            )


def _render_history(topic_id: int, entries: list[ChatEntry]) -> None:
    st.subheader("Question history")
    if not entries:
        st.caption("Questions you ask about this topic will appear here.")
        return

    for entry in entries:
        label = entry.question.replace("\n", " ").strip()
        if len(label) > 56:
            label = label[:53] + "..."
        with st.expander(
            label or "Question",
            expanded=entry.id == entries[-1].id,
        ):
            st.markdown("**You**")
            st.write(entry.question)
            st.markdown("**Assistant**")
            st.markdown(entry.answer)
            st.caption(
                f"Model: {entry.model} · Input tokens: {entry.input_tokens} · "
                f"Output tokens: {entry.output_tokens} · {entry.created_at}"
            )

            confirmation_key = f"confirm_delete_{entry.id}"
            if st.session_state.get(confirmation_key):
                st.warning("Are you sure you want to delete this entry?")
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button("Confirm delete", key=f"confirm_{entry.id}"):
                    delete_chat_entry(entry.id, topic_id)
                    st.session_state.pop(confirmation_key, None)
                    st.rerun()
                if cancel_col.button("Cancel", key=f"cancel_{entry.id}"):
                    st.session_state.pop(confirmation_key, None)
                    st.rerun()
            elif st.button("Delete entry", key=f"delete_{entry.id}"):
                st.session_state[confirmation_key] = True
                st.rerun()


def _render_black_scholes_theory() -> None:
    st.subheader("Assumptions of the Black-Scholes-Merton model")
    st.markdown(
        """
        The classical model makes the following simplifying assumptions:

        1. **Underlying-price dynamics:** The asset price follows geometric
           Brownian motion. Its paths are continuous, with no jumps, and its
           drift and volatility are constant.
        2. **Constant market inputs:** The risk-free interest rate and volatility
           are known and constant over the option's life.
        3. **No dividends:** The original Black-Scholes model assumes the
           underlying pays no dividends before expiry.
        4. **European exercise:** The option can be exercised only at maturity.
        5. **Frictionless trading:** There are no transaction costs or taxes,
           assets are perfectly divisible, and trading and portfolio rebalancing
           can take place continuously.
        6. **Unrestricted financing and short selling:** Investors can borrow
           and lend at the risk-free rate and can short-sell the underlying
           without restrictions.
        7. **No arbitrage:** There is no strategy with zero upfront cost that
           guarantees a non-negative payoff and a positive payoff in at least
           one possible outcome.
        """
    )

    with st.container(border=True):
        st.subheader("Equations and pricing method")
        st.markdown("**Underlying price process**")
        st.latex(r"dS_t = \mu S_t\,dt + \sigma S_t\,dW_t")
        st.caption(
            "S is the underlying price, μ is its expected return, σ is its "
            "annualized volatility, and W is a Brownian-motion shock."
        )

        st.markdown("**European call and put prices**")
        st.latex(
            r"""
            \begin{aligned}
            d_1 &= \frac{\ln(S_0/K) + (r-q+\frac{1}{2}\sigma^2)T}
                         {\sigma\sqrt{T}}, \\
            d_2 &= d_1-\sigma\sqrt{T}, \\
            C_E &= S_0 e^{-qT}N(d_1)-K e^{-rT}N(d_2), \\
            P_E &= K e^{-rT}N(-d_2)-S_0 e^{-qT}N(-d_1).
            \end{aligned}
            """
        )
        st.caption(
            "S₀ is spot price, K is strike, T is years to expiry, r is the "
            "continuously compounded risk-free rate, q is continuous dividend "
            "yield, σ is volatility, and N is the standard normal cumulative "
            "distribution."
        )

        st.markdown("**American option pricing by a 500-step binomial tree**")
        st.latex(
            r"""
            \begin{aligned}
            \Delta t &= T/n, \quad
            u=e^{\sigma\sqrt{\Delta t}}, \quad
            d=e^{-\sigma\sqrt{\Delta t}}, \\
            p &= \frac{e^{(r-q)\Delta t}-d}{u-d}, \\
            V &= \max\left(\text{exercise value},
                e^{-r\Delta t}\left[pV_{\text{up}}+(1-p)V_{\text{down}}\right]\right).
            \end{aligned}
            """
        )
        st.caption(
            "At each node, the tree compares exercising immediately with "
            "holding the option. The classical no-dividend call with a "
            "non-negative interest rate is priced equal to its European call."
        )

    with st.container(border=True):
        st.subheader("Interactive option-pricing dashboard")
        st.caption(
            "European values use the closed-form equations above. American "
            "values use the binomial tree. The dividend-yield input extends "
            "the original no-dividend model."
        )
        st.caption(
            "Rates and volatility are annualized; r and q are continuously "
            "compounded. Enter spot and strike in matching units."
        )

        input_columns = st.columns(3)
        with input_columns[0]:
            spot = st.number_input(
                "Spot price S₀",
                min_value=0.01,
                max_value=1_000_000.0,
                value=100.0,
                step=1.0,
                format="%.2f",
                key="bs_spot_price",
            )
            time_to_maturity = st.number_input(
                "Time to maturity (years)",
                min_value=0.01,
                max_value=10.0,
                value=1.0,
                step=0.1,
                format="%.2f",
                key="bs_time_to_maturity",
            )
        with input_columns[1]:
            strike = st.number_input(
                "Strike price K",
                min_value=0.01,
                max_value=1_000_000.0,
                value=100.0,
                step=1.0,
                format="%.2f",
                key="bs_strike_price",
            )
            risk_free_rate_percent = st.number_input(
                "Risk-free rate r (%)",
                min_value=-5.0,
                max_value=25.0,
                value=5.0,
                step=0.25,
                format="%.2f",
                key="bs_risk_free_rate",
            )
        with input_columns[2]:
            volatility_percent = st.number_input(
                "Volatility σ (%)",
                min_value=5.0,
                max_value=200.0,
                value=20.0,
                step=1.0,
                format="%.2f",
                key="bs_volatility",
            )
            dividend_yield_percent = st.number_input(
                "Continuous dividend yield q (%)",
                min_value=0.0,
                max_value=20.0,
                value=0.0,
                step=0.25,
                format="%.2f",
                key="bs_dividend_yield",
            )

        risk_free_rate = risk_free_rate_percent / 100
        volatility = volatility_percent / 100
        dividend_yield = dividend_yield_percent / 100
        european_call, european_put = european_option_prices(
            spot,
            strike,
            time_to_maturity,
            risk_free_rate,
            volatility,
            dividend_yield,
        )
        american_call, american_put = american_option_prices(
            spot,
            strike,
            time_to_maturity,
            risk_free_rate,
            volatility,
            dividend_yield,
        )

        st.markdown("**Current option values**")
        put_header, call_header = st.columns(2)
        put_header.markdown("**Put**")
        call_header.markdown("**Call**")
        for exercise_style, put_value, call_value in (
            ("European", european_put, european_call),
            ("American", american_put, american_call),
        ):
            put_column, call_column = st.columns(2)
            with put_column:
                with st.container(border=True):
                    st.metric(
                        f"{exercise_style} put",
                        f"{put_value:,.4f}",
                    )
            with call_column:
                with st.container(border=True):
                    st.metric(
                        f"{exercise_style} call",
                        f"{call_value:,.4f}",
                    )
        st.caption("Option prices use the same units as the spot and strike prices.")


def _render_assistant(topic: Topic, topic_path: list[Topic]) -> None:
    st.subheader("Ask OpenAI")
    st.caption("Responses and usage are saved to this topic's history.")
    question_key = f"assistant_question_{topic.id}"
    instructions_key = f"assistant_instructions_{topic.id}"
    drafts = st.session_state.setdefault("assistant_drafts", {})
    default_model_instructions = default_instructions(topic_path)
    if st.session_state.get("reset_instructions_for") == topic.id:
        st.session_state[instructions_key] = default_model_instructions
        st.session_state.pop("reset_instructions_for", None)
    elif instructions_key not in st.session_state:
        st.session_state[instructions_key] = default_model_instructions
    if st.session_state.get("clear_prompt_for") == topic.id:
        st.session_state[question_key] = ""
        drafts[topic.id] = ""
        st.session_state.pop("clear_prompt_for", None)
    if question_key not in st.session_state and topic.id in drafts:
        st.session_state[question_key] = drafts[topic.id]

    pending_request = st.session_state.get("pending_assistant_request")
    is_processing = (
        pending_request is not None and pending_request["topic_id"] == topic.id
    )
    instructions = st.text_area(
        "Instructions for OpenAI",
        height=180,
        key=instructions_key,
        disabled=is_processing,
        help="These reset to the topic default when you submit a question.",
    )
    model = st.selectbox("Model", MODEL_OPTIONS, key="assistant_model")
    max_output_tokens = st.number_input(
        "Maximum output tokens",
        min_value=100,
        max_value=8192,
        value=500,
        step=100,
        key="assistant_max_output_tokens",
    )
    question = st.text_area(
        "Your question",
        height=110,
        key=question_key,
        disabled=is_processing,
    )
    submitted = st.button("Ask", key="ask_assistant", disabled=is_processing)
    drafts[topic.id] = question

    if submitted:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            st.error(
                "Set the OPENAI_API_KEY environment variable before sending a question."
            )
        elif not question.strip():
            st.warning("Enter a question before submitting.")
        else:
            st.session_state.pop("assistant_error", None)
            st.session_state["pending_assistant_request"] = {
                "topic_id": topic.id,
                "question": question.strip(),
                "instructions": instructions,
                "model": model,
                "max_output_tokens": int(max_output_tokens),
            }
            st.session_state["reset_instructions_for"] = topic.id
            st.rerun()

    pending_request = st.session_state.get("pending_assistant_request")
    if pending_request is not None and pending_request["topic_id"] == topic.id:
        with st.spinner("Processing your prompt..."):
            try:
                reply = create_reply(
                    api_key=os.environ["OPENAI_API_KEY"],
                    model=pending_request["model"],
                    max_output_tokens=pending_request["max_output_tokens"],
                    topic_path=topic_path,
                    history=get_history(topic.id, limit=8),
                    question=pending_request["question"],
                    instructions=pending_request["instructions"],
                )
            except OpenAIError as error:
                st.session_state["assistant_error"] = (
                    topic.id,
                    f"OpenAI request failed: {error}",
                )
            else:
                if reply.input_tokens is None or reply.output_tokens is None:
                    st.session_state["assistant_error"] = (
                        topic.id,
                        "OpenAI returned a response without token usage details.",
                    )
                else:
                    try:
                        save_chat_entry(
                            topic_id=topic.id,
                            question=pending_request["question"],
                            answer=reply.answer,
                            model=pending_request["model"],
                            input_tokens=reply.input_tokens,
                            output_tokens=reply.output_tokens,
                        )
                    except sqlite3.Error as error:
                        st.session_state["assistant_error"] = (
                            topic.id,
                            f"Could not save this response to history: {error}",
                        )
                    else:
                        st.session_state["last_prompt_usage"] = (
                            topic.id,
                            reply.input_tokens,
                            reply.output_tokens,
                        )
                        st.session_state["clear_prompt_for"] = topic.id
                        drafts[topic.id] = ""
        st.session_state.pop("pending_assistant_request", None)
        st.rerun()

    assistant_error = st.session_state.get("assistant_error")
    if assistant_error is not None and assistant_error[0] == topic.id:
        st.error(assistant_error[1])

    last_usage = st.session_state.get("last_prompt_usage")
    if last_usage is not None and last_usage[0] == topic.id:
        st.success(
            f"Latest response tokens — input: {last_usage[1]}, "
            f"output: {last_usage[2]}"
        )
    _render_history(topic.id, get_history(topic.id))


def _render_browser_monitor() -> None:
    endpoint = os.environ.get("FINANCE_NOTEBOOK_MONITOR_URL")
    token = os.environ.get("FINANCE_NOTEBOOK_MONITOR_TOKEN")
    if not endpoint or not token:
        return

    endpoint_json = json.dumps(endpoint)
    token_json = json.dumps(token)
    components.html(
        f"""
        <script>
        (() => {{
            const endpoint = {endpoint_json};
            const token = {token_json};
            let clientId;
            try {{
                clientId = sessionStorage.getItem("finance-notebook-client");
                if (!clientId) {{
                    clientId = crypto.randomUUID();
                    sessionStorage.setItem("finance-notebook-client", clientId);
                }}
            }} catch (error) {{
                clientId = crypto.randomUUID();
            }}

            function report(state, useBeacon = false) {{
                const body = JSON.stringify({{token, client_id: clientId, state}});
                if (useBeacon && navigator.sendBeacon) {{
                    const queued = navigator.sendBeacon(
                        endpoint,
                        new Blob([body], {{type: "text/plain"}})
                    );
                    if (queued) return;
                }}
                fetch(endpoint, {{
                    method: "POST",
                    mode: "no-cors",
                    headers: {{"Content-Type": "text/plain"}},
                    body,
                    keepalive: true
                }}).catch(error => console.warn(
                    "Notebook browser monitor heartbeat failed.", error
                ));
            }}

            report("connected");
            const heartbeat = setInterval(() => report("connected"), 2500);
            window.__financeNotebookMonitor = {{heartbeat, report}};
            window.addEventListener("pagehide", () => {{
                clearInterval(heartbeat);
                report("disconnected", true);
            }}, {{once: true}});
        }})();
        </script>
        """,
        height=0,
    )


def main() -> None:
    load_dotenv()
    st.set_page_config(
        page_title="Finance & Economics Notebook",
        page_icon="📚",
        layout="wide",
    )
    _render_browser_monitor()
    initialize_database()

    topics = list_topics()
    topic_by_id = {topic.id: topic for topic in topics}
    selected_id = st.session_state.get("selected_topic_id")
    selected_topic = topic_by_id.get(selected_id)
    selected_topic_path = (
        get_topic_path(selected_topic.id) if selected_topic is not None else []
    )
    collapsed_topic_ids = set(st.session_state.get("collapsed_topic_ids", set()))
    expanded_topic_ids = {
        topic.id for topic in selected_topic_path
    } - collapsed_topic_ids

    with st.sidebar:
        is_processing = (
            st.session_state.get("pending_assistant_request") is not None
        )
        if st.button(
            "Home",
            key="open_home",
            use_container_width=True,
            disabled=is_processing,
        ):
            _save_prompt_draft(st.session_state.get("selected_topic_id"))
            st.session_state.pop("selected_topic_id", None)
            st.session_state.pop("adding_topic_under", None)
            st.session_state.pop("show_root_topic_form", None)
            st.session_state.pop("confirm_delete_topic_id", None)
            st.rerun()
        st.title("Notebook")
        _render_sidebar_styles(topics, selected_id)
        _render_topic_tree(topics, expanded_topic_ids)
        at_highest_level = (
            selected_topic is None or selected_topic.parent_id is None
        )
        if at_highest_level:
            root_form_open = st.session_state.get("show_root_topic_form", False)
            if st.button(
                "Cancel adding element" if root_form_open else "+ Add element",
                key="add_root_topic",
                use_container_width=True,
                disabled=is_processing,
            ):
                if root_form_open:
                    st.session_state.pop("show_root_topic_form", None)
                else:
                    _save_prompt_draft(
                        st.session_state.get("selected_topic_id")
                    )
                    st.session_state["show_root_topic_form"] = True
                st.session_state.pop("adding_topic_under", None)
                st.session_state.pop("confirm_delete_topic_id", None)
            if st.session_state.get("show_root_topic_form"):
                _render_add_topic_form(None, "root")

        selected_id = st.session_state.get("selected_topic_id")
        if selected_id in topic_by_id:
            if st.button(
                "Delete selected item",
                key="delete_selected_topic",
                disabled=is_processing,
            ):
                st.session_state["confirm_delete_topic_id"] = selected_id
                st.session_state.pop("adding_topic_under", None)
            if st.session_state.get("confirm_delete_topic_id") == selected_id:
                st.warning(
                    "Deleting this item will also delete all nested components "
                    "and their saved question history. Are you sure?"
                )
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button(
                    "Confirm delete",
                    key="confirm_topic_delete",
                    disabled=is_processing,
                ):
                    if delete_topic(selected_id):
                        deleted_topic = topic_by_id[selected_id]
                        if (
                            deleted_topic.parent_id is not None
                            and deleted_topic.parent_id in topic_by_id
                        ):
                            next_selected_id = deleted_topic.parent_id
                        else:
                            remaining_roots = [
                                topic
                                for topic in topics
                                if topic.parent_id is None and topic.id != selected_id
                            ]
                            next_selected_id = (
                                remaining_roots[0].id if remaining_roots else None
                            )
                        if next_selected_id is None:
                            st.session_state.pop("selected_topic_id", None)
                        else:
                            st.session_state["selected_topic_id"] = next_selected_id
                        st.session_state.get("assistant_drafts", {}).pop(
                            selected_id,
                            None,
                        )
                        st.session_state["collapsed_topic_ids"] = set()
                        st.session_state.pop("adding_topic_under", None)
                        st.session_state.pop("show_root_topic_form", None)
                        st.session_state.pop("confirm_delete_topic_id", None)
                        st.rerun()
                    st.error("This item no longer exists.")
                if cancel_col.button(
                    "Cancel",
                    key="cancel_topic_delete",
                    disabled=is_processing,
                ):
                    st.session_state.pop("confirm_delete_topic_id", None)
                    st.rerun()

    if selected_topic is None:
        left, right = st.columns([1.8, 1])
        with left:
            st.title("Finance & Economics Notebook")
            st.write(
                "A personal, interactive notebook for financial, mathematical, "
                "and economic ideas. Organize material into nested topics, build "
                "interactive dashboards, and keep topic-specific AI conversations "
                "together with your notes."
            )
            st.subheader("Getting started")
            st.write(
                "Choose a topic from the notebook on the left, or add an element "
                "to start building your own hierarchy. Topic pages are placeholders "
                "for now; explanations, theory, and interactive visualizations can "
                "be added as the project grows."
            )
            st.markdown("**Initial topics**")
            st.write("Linear Regression · Black-Scholes Model · Liability Driven Investment")
        with right:
            st.info("Select a topic to open its page and topic-specific assistant.")
    else:
        left, right = st.columns([1.8, 1])
        with left:
            st.title(selected_topic.name)
            st.caption(" / ".join(topic.name for topic in selected_topic_path))
            topic_path_names = tuple(
                topic.name for topic in selected_topic_path
            )
            if topic_path_names == BLACK_SCHOLES_THEORY_PATH:
                _render_black_scholes_theory()
            else:
                st.write(
                    "This topic page is ready for its own explanations, theory, "
                    "interactive charts, and other learning materials."
                )
                st.info(
                    "Topic content is a placeholder and can be developed independently."
                )
        with right:
            with st.container(key="assistant_panel"):
                _render_assistant(selected_topic, selected_topic_path)


if __name__ == "__main__":
    main()
