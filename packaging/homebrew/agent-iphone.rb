# Homebrew formula template for agent-iphone (macOS arm64 & Linux x86_64/arm64).
# Update `version` and `sha256` entries from the GitHub Release `SHA256SUMS` artifact
# when cutting a new release tag `vX.Y.Z`.
class AgentIphone < Formula
  desc "Single-binary pure-Rust CLI and MCP server for physical iPhone automation"
  homepage "https://github.com/minpeter/agent-iphone"
  version "0.4.33"
  license "AGPL-3.0-only"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/minpeter/agent-iphone/releases/download/v#{version}/agent-iphone-v#{version}-darwin-arm64.tar.gz"
      sha256 "REPLACE_WITH_SHA256_FROM_RELEASE_SHA256SUMS_DARWIN_ARM64"
    end
  end

  on_linux do
    if Hardware::CPU.arm? && Hardware::CPU.is_64_bit?
      url "https://github.com/minpeter/agent-iphone/releases/download/v#{version}/agent-iphone-v#{version}-linux-arm64.tar.gz"
      sha256 "REPLACE_WITH_SHA256_FROM_RELEASE_SHA256SUMS_LINUX_ARM64"
    elsif Hardware::CPU.intel?
      url "https://github.com/minpeter/agent-iphone/releases/download/v#{version}/agent-iphone-v#{version}-linux-x86_64.tar.gz"
      sha256 "REPLACE_WITH_SHA256_FROM_RELEASE_SHA256SUMS_LINUX_X86_64"
    end
  end

  def install
    bin.install "agent-iphone"
    bin.install "agent-iphone-mcp"
    doc.install "README.md", "THIRD_PARTY_NOTICES" if File.exist?("README.md")

    generate_completions_from_executable(bin/"agent-iphone", "completions", shells: [:bash, :zsh, :fish])
  end

  def caveats
    <<~EOS
      Optional: download local AetherUI vision/OCR models with:
        agent-iphone models download-aether

      Run local readiness checks with:
        agent-iphone doctor
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/agent-iphone --version")
    assert_match "agent-iphone", shell_output("#{bin}/agent-iphone completions bash")
  end
end
