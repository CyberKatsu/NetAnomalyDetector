# Security Policy

## Supported Versions

Security fixes are applied to the latest `main` branch.

## Reporting a Vulnerability

Please do not open public GitHub issues for suspected vulnerabilities.

Send reports to: cyberkatsu@pm.me (replace with your real address before publishing).

Include:
- A clear description of the issue and impacted component.
- Steps to reproduce or a proof of concept.
- Potential impact.
- Suggested remediation (optional).

## Response Targets

- Initial acknowledgement: within 3 business days.
- Triage and severity assessment: within 7 business days.
- Fix timeline: depends on severity and complexity.

We will coordinate disclosure after a fix is available.

---

## Security Best Practices

### Before Deploying to Production

1. **Change all default credentials and secrets:**
   - Set `POSTGRES_PASSWORD` to a strong, random password
   - Set `NAD_API_KEY` to a long random secret (e.g., `openssl rand -hex 32`)
   - Store secrets in a `.env` file (never commit to version control)

2. **Configure CORS origins:**
   - Set `NAD_API_ALLOWED_ORIGINS` to your actual frontend domain(s)
   - Remove localhost/127.0.0.1 in production

3. **Database security:**
   - Use a dedicated, non-root database user
   - Restrict database network access to the API container only
   - Enable PostgreSQL SSL/TLS for remote deployments

4. **API key management:**
   - Rotate API keys regularly
   - Use strong, random keys (minimum 32 characters)
   - Consider using key rotation policies for long-lived deployments

5. **Enable HTTPS in production:**
   - Run behind a reverse proxy (nginx, Caddy) with TLS
   - Use environment variables to configure origins based on scheme (http/https)

6. **Monitor and log:**
   - Enable request logging and anomaly monitoring
   - Monitor authentication failures (invalid API keys)
   - Review database access patterns

7. **Keep dependencies updated:**
   - Run `pip install --upgrade pip` and `pip install -U -r requirements.txt` regularly
   - Monitor for CVEs in FastAPI, SQLAlchemy, TensorFlow, and other dependencies
   - Subscribe to security advisories

8. **MLflow security (if exposed):**
   - Never expose MLflow UI publicly without authentication
   - Use a reverse proxy with authentication if MLflow needs to be accessed remotely

### Attack Surface

- **API authentication:** Relies on `X-API-Key` header. Consider OAuth2/JWT for production.
- **CSV upload:** File size-limited (2MB default), but validate file content more strictly in sensitive environments.
- **Database:** Accessible only from within the Docker network in compose setup; ensure credentials are strong.
- **Rate limiting:** In-memory per IP; does not survive container restarts. Use Redis-backed rate limiting for production.

### Environment Variables

All sensitive configuration should be set via environment variables:
- Never hardcode secrets in code or configuration files
- Use `.env` files locally (add to `.gitignore`)
- Use secrets management systems (HashiCorp Vault, AWS Secrets Manager, etc.) in production
- Document all environment variables in `.env.example` with safe defaults

### Data Privacy

- By default, raw input features are NOT stored (`STORE_RAW_FEATURES=false`)
- Only anonymized predictions and statistics are persisted
- If you need to store raw features, ensure your data retention policies comply with relevant regulations (GDPR, CCPA, etc.)
