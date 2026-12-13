# Code signing (Windows)

Unsigned `FeynML.exe` and `FeynML-Setup-*.exe` trigger Microsoft SmartScreen
("Windows protected your PC"). Signing removes the "unknown publisher" warning.
Reputation still has to build up for a new certificate, so the first few
hundred downloads may still be warned.

**Nothing here is automated yet.** The build signs nothing until a certificate
is configured. Never commit a certificate, its password or a token.

## 1. Get a certificate

| Option | Cost (approx.) | Notes |
|--------|----------------|-------|
| OV code-signing certificate (Sectigo, DigiCert, SSL.com…) | 200–500 USD/yr | Since June 2023 the private key must live on a hardware token or cloud HSM. |
| EV code-signing certificate | 300–700 USD/yr | Immediate SmartScreen reputation; hardware token / cloud HSM. |
| Azure Trusted Signing | ~10 USD/month | Cloud signing; needs an organisation with 3+ years of history (individual developers: check current eligibility). |
| SignPath.io (open source) | free for eligible OSS | Signing happens in their CI from your GitHub build. |

## 2. Sign the EXE (after `build.bat`)

```bat
signtool sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 ^
    /n "Your Publisher Name" dist\FeynML_Portable\FeynML.exe
signtool verify /pa /v dist\FeynML_Portable\FeynML.exe
```

Always timestamp (`/tr`): without it the signature expires with the certificate.

## 3. Sign the installer

In Inno Setup: *Tools → Configure Sign Tools*, add a tool named `feynmlsign`:

```
signtool sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 /n "Your Publisher Name" $f
```

then uncomment `SignTool=feynmlsign` and `SignedUninstaller=yes` in
`installer/FeynML.iss` and run `build.bat installer`. Sign the EXE (step 2)
**before** building the installer, so the installed EXE is signed too.

## 4. Verify before publishing

- Right-click → Properties → Digital Signatures shows the publisher and a timestamp.
- `Get-AuthenticodeSignature dist\FeynML-Setup-2.0.0.exe` → `Status: Valid`.
- Publish SHA-256 checksums of the signed files (signing changes the hash).
