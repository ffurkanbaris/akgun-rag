# Private-beta production runbook

Deploy on an Ubuntu LTS VPS with a dedicated `doc-rag` shell/deployment user,
Docker Engine/Compose, key-only SSH, automatic security updates, and a firewall
exposing only 22, 80, and 443. Store runtime secrets in `/etc/doc-rag/app.env` and backup
credentials in `/etc/doc-rag/backup.env`; both must be owned by root and mode
`0600`. The production Compose overlay loads `/etc/doc-rag/app.env` directly;
do not place production secrets in the repository's `.env` file. The supplied
systemd units run as root solely so Docker Compose can read these root-owned
files; the application containers still run as the unprivileged `appuser`.

## Deploy and rollback

1. Run the GitHub Actions checks on a clean commit.
2. On the VPS, update the checked-out release and run
   `docker compose -f docker-compose.yml -f docker-compose.production.yml up -d --build`.
3. Wait for `curl -fsS https://$APP_DOMAIN/ready`, then log in and run one
   upload/query smoke test.
4. If readiness or smoke testing fails, restore the previous image/revision,
   rerun the same Compose command, and confirm `/ready` before ending the
   incident.

## Backup and restore

Install Restic, configure an encrypted S3-compatible repository in
`/etc/doc-rag/backup.env`, and enable `doc-rag-backup.timer`. It retains 30
daily and 12 monthly backups. Once each month, restore a snapshot into an
isolated PostgreSQL/Qdrant stack and verify source metadata plus a tenant-
scoped query. The target is RPO 24 hours and RTO 4 hours.

## Monitoring and privacy

Configure Sentry with `SENTRY_DSN` and release/environment tags. Configure
Better Stack to check `/ready` every minute and alert on two consecutive
failures or TLS-expiry warnings. Do not log tokens, prompts, document text, or
signed URLs. Users must be told that retrieved document excerpts are sent to
Gemini to answer their questions.
