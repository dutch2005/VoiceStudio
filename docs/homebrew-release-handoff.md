# Homebrew release handoff

The VoiceStudio cask lives in a separate repository,
[debpalash/homebrew-tap](https://github.com/debpalash/homebrew-tap/blob/main/Casks/voicestudio.rb).
Publishing a VoiceStudio release does not update that repository. Do not edit the
tap from a VoiceStudio release job without separate write authorization.

After a stable release has both macOS DMGs and its final SHA256SUMS.txt:

1. Verify the SHA-256 for each downloaded DMG against the release manifest. Use
   the final distributed DMGs, not interim unsigned or pre-repackaging files.
2. In the tap, update only the `version` and the matching ARM and Intel
   `sha256` values in `Casks/voicestudio.rb`. The current URL template points
   at `debpalash/VoiceStudio` and should not change for a regular release.
3. On macOS, refresh the tap and validate the cask with
   `brew audit --cask debpalash/tap/voicestudio`. Verify
   `brew fetch --cask debpalash/tap/voicestudio` fetches and checks the right DMG.
   Test `brew upgrade --cask debpalash/tap/voicestudio` from the last cask on
   the supported Mac architectures before considering the migration complete.

If the tap repair is pending, point users to the
[DMG fallback](install/macos.md#install-with-homebrew).
