# Finance & Economics Notebook

A Streamlit starter app for organizing financial, mathematical, and economic
learning materials into nested topics. Each topic has its own page and saved
OpenAI question history.

## Run locally

1. Create and activate a virtual environment.
2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Add your OpenAI API key to the root `.env` file:

   ```powershell
   OPENAI_API_KEY=your-api-key
   ```

4. Start the app from the project folder using either option:

   ```powershell
   # Direct Streamlit command
   python -m streamlit run app.py

   # Or use the launcher script
   python run.py
   ```

Both commands start Streamlit on its default local address, usually
`http://localhost:8501`.
When started with `python run.py`, the launcher monitors browser tabs and stops
the Streamlit server after all tabs have disconnected for 15 seconds. This is
best-effort: browser crashes or blocked local requests can delay shutdown by
several seconds; if the browser cannot reach the local monitor endpoint, the
launcher cannot detect the disconnect and stays running. Auto-shutdown is for
browser tabs on the same computer, not remote devices. Refreshing or reconnecting
within the grace period keeps the server running. When started with the direct
Streamlit command, close the server with Ctrl+C in the terminal.

The `.env` file is ignored by Git so your key stays local. Replace the
placeholder value in the provided file with your key.

The notebook and chat history are stored locally in `data/notebook.sqlite3`.
Set `NOTEBOOK_DATABASE_PATH` to use a different SQLite file.

## Navigation and prompts

Use **Add element** at the bottom of the topic tree to create a top-level topic;
it is available at Home and on top-level pages only. Select a topic to reveal its
path and one level of children; **Add component under {topic}** appears after that
topic's visible subtree. Topic colors become less red at deeper levels, with
connector branches showing the hierarchy. The selected topic can be deleted from
the bottom of the sidebar after confirmation; deleting a parent also removes its
descendants and saved chat history.

Assistant drafts are kept separately for each topic while navigating. Submitting
a prompt disables the input while the response is being processed, then clears
it after a successful response. The latest saved answer opens automatically,
and the assistant panel stays accessible while scrolling long topic pages.
Instructions sent to OpenAI are visible and editable for each topic; submitting
a question resets them to that topic's default instructions.

## Project map

```text
app.py                         Streamlit layout, navigation, and UI interactions
run.py                         Starts Streamlit using the current Python interpreter
pyproject.toml                 Package metadata and runtime dependencies
src/finance_notebook/
  black_scholes.py             European and American option valuation
  database.py                  Topic hierarchy and persistent chat-history storage
  openai_service.py            Topic-aware OpenAI Responses API integration
tests/
  test_black_scholes.py        European and American pricing tests
  test_database.py             Persistence and hierarchy tests
data/                          Local SQLite database (created on first run)
```

The initial Linear Regression, Black-Scholes Model, and Liability Driven
Investment pages are placeholders. Add nested topics from the sidebar; each
topic is a page in its own right. Future topic-specific content can be developed
in separate modules without changing the persistence or assistant layers. The
Black-Scholes Model includes a Theory subtopic with the classical model
assumptions, readable equations, and an interactive dashboard for European and
American call and put valuations. European prices use the closed-form formula;
American prices use a 500-step Cox-Ross-Rubinstein binomial tree.

## Tests

```powershell
python -m unittest discover -s tests
```
