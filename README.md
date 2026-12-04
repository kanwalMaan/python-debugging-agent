# Python Code Debugging Agent

A Streamlit application that analyses Python code and an optional
traceback, explains likely problems, and suggests corrected code.

## Features

- Original code syntax checking.
- AI explanations and suggested corrections.
- Suggested code syntax verification with up to three attempts.
- Short-term debugging history with a clear-memory button.
- PyPI package information lookup.
- LangSmith tracing of graph steps, model calls, and tool calls.

## Limitations

- Submitted and suggested code is not executed.
- Passing syntax verification does not guarantee correct runtime behavior.
- AI suggestions may be incorrect.
- PyPI metadata describes published packages, not locally installed packages.
- Memory is temporary and is not stored permanently.

## Tests checked

- Missing quotation mark: suggested correction passed syntax verification.
- Missing colon: suggested correction passed syntax verification.
e.g:-for number in range(3)
    print(number)
- List index out of range: valid syntax passed the initial check; the AI used the supplied IndexError traceback to   explain the invalid index and suggest a correction.
e.g:- numbers = [10, 20, 30]
print(numbers[3])
- Deliberately invalid suggestion: workflow stopped after three attempts.
- PyPI lookup: returned package metadata.
- Missing PyPI package: returned a helpful error.
- Invalid package name: returned a validation error.
- LangSmith: recorded graph steps, model calls, and a PyPI tool call.