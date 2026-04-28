# Contributing

Thanks for your interest in improving NetAnomalyDetector.

## Development Setup

1. Use Python 3.11.
2. Create and activate a virtual environment.
3. Install dependencies:
   - `pip install -e ".[dev]"`
4. Run tests:
   - `pytest --tb=short -q --cov=src`
5. Run linting:
   - `ruff check src/ tests/`

## Pull Request Guidelines

- Keep PRs focused and reasonably small.
- Add or update tests for behavior changes.
- Update docs for new config, API, or workflows.
- Ensure CI is passing before requesting review.

## Security Contributions

If your change affects authentication, request validation, or data handling, mention this clearly in the PR description.

For vulnerabilities, follow `SECURITY.md` instead of opening a public issue.
