# Local security design

The supported Windows launcher binds IPv4 loopback. Startup creates no administrator and embeds no account secrets. Passwords use scrypt with random salts. Session and recovery tokens are random, and only their digests are stored. Sessions expire after one day. Cookies use HttpOnly and SameSite Strict. Set PHYTO_HTTPS=1 under an HTTPS deployment.

The API rejects cross-origin writes, applies per-client request limits, checks ownership on parent-child links, restricts administrative inventory, and rejects arbitrary paths for uploads and downloads. Image decoding allows a limited set of formats, dimensions and sizes. Images are re-encoded as JPEG, stripping EXIF before storage. Endpoint tests accept loopback HTTP(S) with redirects disabled. The local computer and its filesystem permissions form the administrative trust boundary.

Protect var/ and backups/ with OS permissions and disk encryption. They may contain email addresses, private records and images. Restore verifies SHA-256 and paths before switching data directories. The database and backup archives are not encrypted by the application. Never place them under public/ or out/. The application has not undergone an independent penetration test.
