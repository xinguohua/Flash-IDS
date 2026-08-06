# Security

## Exposed credential notice

The legacy history of this repository contains a plaintext credential in
`process/reason_graph.py`. The current branch removes the credential from the
working tree and reads live-inference settings from environment variables.

Repository maintainers must still revoke or rotate the exposed credential.
Removing a secret from the latest commit does not invalidate copies in Git
history, forks, caches, or logs. Before declaring the repository remediated,
rewrite the affected history or archive the legacy branch according to the
organization's disclosure and retention policy.

Do not report credentials in a public issue. Contact the repository owner
through a private channel.
