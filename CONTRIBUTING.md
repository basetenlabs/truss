## Contributing

All participation with Truss falls under our [code of conduct](CODE_OF_CONDUCT.md).

## Contribution policy

We only accept contributions from users of Truss (in practice, Baseten users) whose changes come from their own use of the project. Given the cost of review and maintenance, we don't accept unsolicited contributions from non-users, such as changes found by scanning the codebase with AI or other tools. We may ask how you use Truss and close pull requests that don't meet this policy.

Report security issues through our [vulnerability disclosure policy](https://www.baseten.co/security/vdp/), not GitHub issues or pull requests.

## Local development

To get started contributing to the library, all you have to do is clone this repository!

### Setup

**PLEASE NOTE:** the ML ecosystem in general is still not well supported on M1 Macs, and as such, we do not recommend or support local development on M1 for Truss. Truss is well-optimized for use with GitHub Codespaces and other container-based development environments.

We use `asdf` to manage Python binaries and `uv` to manage Python dependencies.

For development in a macOS environment, we use `brew` to manage system packages.

```bash
# Install asdf (or use another method https://asdf-vm.com/)
brew install asdf

# Install `asdf` managed python and uv
asdf plugin add uv
asdf install

# Install uv dependencies
uv sync

# And finally precommit
uv run pre-commit install
```

Then to run the entire test suite

```bash
uv run pytest truss/tests
```

**NOTE:** When you are ready to commit changes, use uv to run `git commit`, because the pre-commit hook is installed within the uv environment:

```bash
uv run git commit
```

## Documentation

To learn about Truss see the [official documentation](https://docs.baseten.co/truss/overview).
