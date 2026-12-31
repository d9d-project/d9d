# Contributing Guide

First off, thank you for considering contributing to **d9d**!

We aim to build a distributed training framework that is **efficient, hackable, and reliable**. To maintain this balance, we adhere to a strong engineering culture: strict type-checking, rigorous linting, and a structured proposal process for major changes.

This document outlines the standards and workflows for contributing to the project.

Before starting work on a major feature, we highly recommend jumping into our [Discord server](https://discord.gg/sNRjDbxVrg) to discuss your approach with the core maintainers!

## Development Setup

**d9d** uses [uv](https://docs.astral.sh/uv/) for dependency management and packaging. You will need Python 3.11+.

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/d9d-project/d9d.git
    cd d9d
    ```

2.  **Install dependencies:**
    ```bash
    # Create .venv and install all workspace packages, including the test packages, with all dependency groups (dev, docs, examples), without extras
    uv sync

    # Install pre-commit hooks
    uv run pre-commit install
    ```

3.  **(Optional) Install extras:**
    ```bash
    # All extras at once, or pick specific ones with `--extra <name>`
    uv sync --all-extras
    ```
    Some extras (`backend-grouped-mm-grouped-gemm`, `backend-expert-parallel-deepep`)
    contain CUDA extensions without usable prebuilt wheels, so uv builds them from source against the locked `torch`
    (pinned revisions live in `[tool.uv.sources]` of `pyproject.toml`). This requires the CUDA 13 toolkit installed at
    `/usr/local/cuda`, and the first build takes a while.

    `uv sync` removes packages that were not requested, so pass the same `--extra`/`--all-extras` flags on every
    subsequent sync. `uv run` (used by the `Makefile`) does not remove them.

## Development Workflow

We provide a `Makefile` to automate common development tasks.

| Command       | Description                                                                                                                   |
|:--------------|:------------------------------------------------------------------------------------------------------------------------------|
| `make test`   | Runs **both** local unit tests and distributed `torchrun` tests on 8 ranks. With fewer than 8 GPUs, run `make test SHARED_GPUS=1` (see [Distributed Tests on Fewer GPUs](#distributed-tests-on-fewer-gpus)). |
| `make lint`   | Runs `ruff` formatting, `ruff` linter checks and type checking using `ty`.                                                    |
| `make mkdocs` | Starts a local documentation server at `localhost:8081`.                                                                      |

## The DEP Process (Design First)

**d9d** is a foundational tool; architectural mistakes are expensive. Therefore, we follow the **D9D Enhancement Proposal (DEP)** process for significant changes.

**You need a DEP if:**
*   You are introducing a new public abstraction, a base module or a major distributed strategy.
*   You are making breaking changes to the public API, once d9d reaches 1.0.

**You DO NOT need a DEP if:**
*   You are fixing bugs.
*   You are adding a new model implementation using existing APIs.
*   You are improving documentation or internal performance (without API changes).
*   You are making a breaking change that introduces no new abstraction, while d9d is on 0.x. Describe the break in the PR description.

👉 **[Read DEP-0001: The DEP Process](./deps/0001-dep-process.md)** for details on how to draft, propose, and implement a DEP.
Start from [`deps/TEMPLATE.md`](./deps/TEMPLATE.md). It says what goes into each section.

## Code Quality Standards

We enforce strict quality standards to keep the codebase maintainable.

### Design Principles

They are not enforced by tooling, but PRs that violate them may be asked to change.

* **Composition over inheritance**: components are small single-responsibility classes wired together (see `packages/d9d/src/d9d/loop/component/`). Avoid "God classes" that accumulate unrelated responsibilities, avoid speculative base classes that exist only to hoard "common" code.
* **Define contracts structurally.** Use a `typing.Protocol` for a *trait* - a secondary capability bolted onto a type that already has its own base class (e.g. `ModuleLateInit` on an `nn.Module`), where you want duck-typed conformance without forcing inheritance. Use an `abc.ABC` when the interface *is* the object's primary identity and the hierarchy is the "main" type (e.g. `PipelineSchedule`). A collaborator with several related operations or its own state is a protocol or an ABC, not a set of callables. A single operation, such as a provider or an event handler, can be a function. In public API, type it with a callable `Protocol` whose argument is a named context object, as the providers in `d9d.loop.control` do.
* **No reflection where it can be avoided.** Avoid `getattr` / `hasattr` / `inspect` and string-name dispatch. Prefer an explicit `match`-`case`, a proper interface, or a factory. Reflection is acceptable *only* when introspection is intrinsic to the feature itself - i.e. declarative registration APIs that cannot work without it, such as a `@subscribe`/`@register` decorator wiring handlers by signature.
* **Inject dependencies; don't reach for them.** Components receive their collaborators as constructor arguments and store them as private fields. Don't pull them from globals/singletons or construct them internally - wiring happens at the edges (`packages/d9d/src/d9d/loop/run/`).
* **What acquires a resource releases it.** Resources are process groups, threads, files and changes to global state. An object that holds them has `close()` and works as a context manager. A function that acquires them for the object it returns is a `@contextmanager`, e.g. `init_dist_context()`. Code that receives the object never closes it.
* **Take only what you use.** A function or a constructor takes only the values it reads. Do not pass a rank, a seed scope or a config through layers that only forward it. The code that needs a value reads it from a collaborator it already gets, e.g. a rank from the injected `DistributedContext`.
* **Reuse before reinventing.** If PyTorch or the stdlib already solves it, use it, rather than hand-rolling an equivalent. Inside d9d, follow the pattern that similar code already uses.
* **No needless indirection.** Don't add a wrapper that only forwards to another function/object without adding meaning. Inline it instead.
* **Validate eagerly, fail fast.** Validate constructor args up front; raise if a method is called outside its required lifecycle scope rather than silently misbehaving.
* **Decide behavior from explicit inputs, not inferred state.** Drive branching with an explicit parameter, not by sniffing the shape/dtype/contents of the data. Inferred checks silently encode invariants the caller and the next reader won't know are there - make them part of the signature instead.
* **Validate at the boundary; trust within it**. Data crossing an untrusted boundary (user config, deserialized state) is validated once at the edge into a model that guarantees its own invariants — that's the validation layer, and we use `pydantic` for it. Pass trusted internal data as plain `dataclasses` and assume it is already valid. Don't re-validate trusted internal data, and don't pass unvalidated raw input deeper than the edge.
* **Separate configuration from behavior.** Config objects describe; classes behave. Don't merge them into one dataclass that needs `__post_init__` magic.
* **Polymorphism for configurable objects via discriminated unions.** When a configurable object has selectable behavior, model the choices as a Pydantic discriminated union and resolve them in a `build_*()` factory with an exhaustive `match (case _: raise)`.
* **One owner per fact.** Keep each fact in one place. Merge duplicated fields into one object, and key per-stage collections by the stage index instead of keeping parallel lists.
* **Respect the layers.** A module lives in the package of its layer, and a lower package never imports a higher one.
* **Count the edits.** Adding a new variant should change few places. If it changes many, move the knowledge into one place.

### Linting and Formatting
We use [Ruff](https://docs.astral.sh/ruff/) for both linting and formatting.
Configuration is strict (see `pyproject.toml` for the authoritative list of enabled rules).

The rule set is broad. The conventions below summarize what it means in practice so you can write
conforming code without memorizing rule codes.

#### Formatting
*   Double quotes, 4-space indentation, 120-char line length.
*   Imports are auto-sorted (`I`). Run `make lint` to fix ordering.

#### Typing and Annotations
*   **Annotate everything public** (`ANN`): function args and return types. `None` returns may be omitted.
*   `typing.Any` is allowed (`ANN401` is off) but should be a last resort.
*   Prefer modern syntax (`UP`, `FA`): `X | Y` over `Optional`/`Union`, builtin generics (`list[int]`),
    and `from __future__ import annotations` where it helps.

#### Naming
*   `snake_case` for functions/variables, `PascalCase` for classes, `UPPER_CASE` for constants.
*   Exceptions: `F` (for `nn.functional`) and `BLOCK_SIZE`/uppercase kernel args are allowed.
*   Private attributes should be prefixed with `_`: `self._something = ...`

#### Boundaries
*   Every package needs `__init__.py` (`INP`); `/example/` is exempt.
*   Only `d9d`, its tests `d9d-dev` and the examples import `d9d`. The other packages lie below it and must not
    (`TID251`).
*   `__init__.py` files expose the package's public surface via an explicit `__all__` re-export list.

#### Test Code
*   Use idiomatic `pytest` (`PT`): `pytest.raises`, fixtures, parametrization.
*   Tests relax several rules: `assert` is allowed, no docstrings/annotations required, private
    access and non-top-level imports are fine.

### Type Checking
We use **[ty](https://github.com/astral-sh/ty)** to ensure type safety.

*   **Coverage:**
    *   **Core Code:** strict type checking is enabled.
    *   **Tests:** Excluded from strict type analysis (`packages/*-dev/**`) - at least for now.
    *   **External Wrappers:** Wrappers of external libraries without type information (e.g., `deep_ep` in `packages/d9d/src/d9d/nn/moe/communications/deepep.py`) are explicitly ignored.

### Testing

The tests and benchmarks of each published package are a workspace package of their own, `packages/<name>-dev`, e.g.
`packages/d9d-dev` and `packages/d9d-kernel-dev`. `uv sync` installs them, so IDEs and tools import them like any other package. Add
test-only dependencies to their `pyproject.toml`. A test package mirrors the layout of its package: the tests of
`d9d/loop/component/` go to `d9d_dev/loop/component/test_<topic>.py`.

Every test has one of two markers:

*   **`local`**: The test runs in one process. It can use a GPU.
*   **`distributed`**: The test runs under `torchrun` on 8 ranks. It gets its context from
    `dist_ctx_factory(DeviceMeshParameters(...))`.

All PRs must pass `make test`.

#### Distributed Tests on Fewer GPUs

The distributed tests always run 8 ranks. With fewer GPUs, run `make test SHARED_GPUS=1`. Several ranks then share one
GPU, so the number of GPUs must divide 8. The ranks run under [CUDA MPS](https://docs.nvidia.com/deploy/mps/index.html),
which makes the tests many times faster. Several ranks on one GPU are experimental in NCCL.

#### What to Test

*   **Test the changed contract.** A feature gets tests of what it promises. A fix gets a test that fails on
    `main`. First coverage of an untested component is a separate PR.
*   **Write few tests.** One test of the contract, parametrized over its cases, is better than many small tests
    of one case each. Add a case to an existing test before you add a test.
*   **Compare with a reference if one computes the same thing.** A kernel has an eager PyTorch version in
    `reference_impl.py`, a model has its Hugging Face original, and a parallel layout has the same model on one
    device. Take the tolerances from `d9d_dev/nn/helper/tolerances.py`. Other code, such as a schedule or a config,
    gets direct assertions on its results.
*   **Use the public API on real objects.** Replace a collaborator with a small fake that implements its protocol.
    Mock only external services, such as trackers. Do not assert on private attributes.
*   **Do not test what tooling enforces,** such as types, imports or package boundaries.

#### How to Write a Test

*   Check errors with `pytest.raises(..., match=...)`.
*   Compare floats with `torch.testing.assert_close()` and exact values with `torch.equal()`. Do not write
    `assert torch.allclose(...)`: it hides the difference.
*   Do not seed: the autouse fixture `fixed_seed` already does.
*   Put shared helpers into a module without the `test_` prefix in the same package.

## Writing

These rules apply to everything we write: code comments, docstrings, documentation pages, DEPs, commit messages
and PR descriptions.

### General Rules

*   **Write as little as the reader needs.** When in doubt, cut.
*   **Put each explanation where the reader looks for it.** Explain a line of code next to that line. Explain how to
    use a feature in the documentation. Explain why a change was made in the PR description.
*   **Use simple English.**
    *   Keep sentences short: at most 20 words in procedures and 25 words in descriptions.
    *   Write one idea per sentence. In procedures, write one instruction per numbered step, in the imperative.
    *   Use the active voice and simple tenses.
    *   Use one term for one concept, and use it everywhere.
    *   Do not stack more than three nouns.
    *   Keep a paragraph about one topic, with at most six sentences. Put the main point first.
*   **Write "can" for what is allowed and "must" for what is required.**
*   **Mark stopgaps.** If a design is a stopgap forced by a current limit, say so in one sentence and name the limit.
    In a DEP, list the deferred work explicitly.
*   **Spell common terms one way.** Write "microbatch", "bf16", "fp32", "I/O", "PyTree" and "Hugging Face". Write MiB
    and GiB for sizes in powers of two. Use American spelling.

### Names

*   **Name a new entity after what it is.** Follow the PyTorch or Hugging Face name for the same idea. Do not reuse a
    word that already means something else in d9d.
*   **Make a name exactly as broad as what it covers.** This also applies to DEP and PR titles.

### Comments

*   **Explain *why*, next to the code.** Put a short comment right above the line it explains. Comment a non-obvious
    condition, a workaround or a choice that looks wrong. Do not restate what the code does. Do not move the
    explanation to a class docstring or a module constant just to have a place for it.
*   **Justify code that looks removable.** Some code exists because of an external limitation, such as a kernel
    requirement or a PyTorch quirk. Say so briefly and name the source, so nobody deletes the code as redundant.
*   **Give every suppression a reason.** Name the rule, not its code, and end with ` - <reason>`, e.g.
    `# ruff: ignore[blind-except] - re-raised in the consuming thread`. If the line gets too long, put the comment on
    its own line above. Lazy imports of optional dependencies (`import-outside-top-level`) need no reason.
*   **Write a TODO as `# TODO(owner): ...`,** once per item, with a link to its issue.
*   **Write comments as sentences** ([PEP 8](https://peps.python.org/pep-0008/#comments)). Start with a capital
    letter, unless the comment starts with a lowercase identifier, and end with a period.

### Docstrings

We follow the [Google Python style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) for docstrings.

*   **Style:** Use Google-style docstrings (`Args:`, `Returns:`, `Raises:`, etc.).
*   **Describe the contract, not the implementation.** Say what the object does, its arguments, return values and
    errors. Implementation choices go into comments. Leave out context the caller does not need and claims the code
    does not guarantee.
*   **No type annotations in docstrings:** Types are already declared in the signature and checked by `ty`. Do not repeat them in the docstring.
*   **Document `__init__`:** Write a docstring even for `__init__`, but keep it short and to the point, e.g. `"""Constructs the ``Trainer`` object."""`.
*   **Public API coverage:** Always write docstrings for everything considered public API.
*   **Write the summary line in the third person.** It fits on one line and ends with a period, e.g. "Computes the
    loss.". An `__init__` summary reads "Constructs the ``X`` object.". A `Raises:` entry starts with "If".
*   **Put identifiers and literals in double backticks,** e.g. ``` ``GroupedLinear`` ``` and ``` ``None`` ```. Do not
    use quotes or Sphinx roles such as `:class:`.
*   **Write tensor shapes one way.** End the description with ```Shape: ``(batch, seq_len, hidden_size)``.```. Use
    parentheses and snake_case dimension names. Use the same name for the same dimension everywhere.
*   **Document fields under `Attributes:`** in data classes, configs and enums. Other classes document their
    arguments in the `__init__` docstring.
*   **Let overrides inherit the contract.** An override may omit its docstring. Document it only if its behavior
    differs from the base contract.
*   **Write a class summary as a noun phrase** that says what an instance is, e.g. "The engine that runs a distributed
    training job.". Do not write "Class that ...". A config starts with "Configuration for", a protocol with
    "Protocol for" and an abstract class with "Abstract base class for".
*   **Write a property docstring as a noun phrase,** e.g. "The current step.", without a `Returns:` section.

### Error Messages

*   **Write a full sentence.** Name the offending value as `name ({value})`. If the caller can fix the problem, say
    how. Never raise an exception without a message.
*   **Write calls with parentheses,** e.g. "Call configure_buffers() first."

## Documentation

### Page Types

Every page has one type. The type decides the structure of the page. The `nav` table in `zensical.toml` decides where
the reader finds it.

| Type           | The page is built around             | Examples                                                               |
|:---------------|:-------------------------------------|:-----------------------------------------------------------------------|
| **Guide**      | One task, step by step               | Quickstart, Installation, Running Jobs, Fine-Tune a Hugging Face Model |
| **Concept**    | One idea that spans several features | How d9d Works, Choosing Parallelism, d9d and Other Frameworks          |
| **Feature**    | One feature or subsystem             | Training Loop, Checkpointing, Model State Mapper, LoRA                 |
| **Navigation** | Links to other pages                 | The landing page, Table of Contents, Modules                           |

Every page starts with `## About`, one paragraph, except the landing page and the Table of Contents. The rest depends
on the type:

*   **Guide**: About says which task the page solves. Then comes one section per step or per variant of the task.
    Explain only what the reader needs for the step. A guide with a script keeps it in `example/guide/<name>`. Its
    `## Run the Example` comes after About, with the commands and their output, and the page includes the full
    script with `--8<--`.
*   **Concept**: About says which question the page answers. The page reads like a lecture: top to bottom, away from
    the keyboard, and each section builds on the previous ones. It links to the feature pages for details and has no
    `## Usage` and no `## API Reference`.
*   **Feature**: About says what the feature is. Then come sections on how it works and on its limits, `## Usage` with
    a short example for anything users call directly, and `## API Reference` with the `:::` blocks. Ideas that span
    several features belong on a concept page. The pages under Internals are feature pages for readers who extend
    d9d.
*   **Navigation**: The Table of Contents and the section indexes give each page one line: a link and a description.
    Every page in `nav` appears in the Table of Contents. `README.md` repeats the landing page `docs/index.md`, so
    change both together.

### Writing Pages

Pages follow the [Writing](#writing) rules above, plus these:

*   **Say what a feature does and how to use it.** Leave internals (host syncs, alignment, fallback paths) to code
    comments. The pages under Internals are the exception: they explain the mechanisms to readers who extend d9d.
*   **Follow the structure of the page type** (see [Page Types](#page-types)).
*   **Show code that runs.** Guides include their script with `--8<-- "example/guide/<name>/<file>"`, so the page
    always shows the code that runs. Run the script before you change the page.
*   **Keep each section about one topic.**
*   **Write one paragraph per line.** Do not wrap lines by hand. Use soft wrapping in your editor.
*   **Indent list items by four characters.** Write `*   ` for bullets and `1.  ` for numbered items, so nested
    blocks line up at four spaces.
*   **Use bold only for labels and for a term where you define it.** Do not use bold for emphasis.
*   **Write a labeled list item as `**Label**: Sentence.`** Put the colon outside the bold text. Start the text after
    it with a capital letter and end it with a period.
*   **Write short, real examples.** Use real names from the API. Show configs and environment variables in the form
    users type them.
*   **State facts, not adjectives.** Do not write "efficient", "highly optimized", "powerful" or "seamless". Say what
    makes it fast (a fused kernel, no host sync), or show a benchmark with the hardware and dtype in the heading.
*   **State the limits users must know.** Name the required hardware, dtypes and extras (`d9d[...]`), and what the
    feature does not support.
*   **Do not repeat the API reference.** Arguments and return values come from the docstrings. Use prose for concepts
    and choices.
*   **Link the sources.** Link the paper for a method and the repository for an external library.
*   **Update the documentation in the same PR.** If a change affects what users see or do, update the pages with it.

### Examples and Recipes

`example/` holds two kinds of scripts:

*   **Guides** (`example/guide/<name>`): The scripts of the guide pages. Keep them short, because the page explains
    them.
*   **Recipes** (`example/recipe/<name>`): Complete scripts for one use case, e.g. a classifier or a multi-head model,
    to copy code from. A recipe starts with a comment that says what it shows and how to run it. It runs as is.

### Site and Navigation

The site is built with **Zensical**.

*   **Location:** Page sources live in `docs/`; the code they document lives in `packages/*/src/`.
*   **Building:** Run `make mkdocs` to preview changes locally.
*   **Registering pages (`zensical.toml`):** The site navigation is **not** auto-generated from the `docs/` directory - it is defined explicitly in the `nav` table of `zensical.toml`. Whenever you add, remove, rename, or move a page under `docs/`, you must update `nav` accordingly. New top-level subsystems should also be added to the appropriate section (and mirrored in `docs/toc.md`).

## Commit Messages and PRs

We use [Semantic Release](https://python-semantic-release.readthedocs.io/en/latest/) to automate versioning and changelogs. **Your commit messages must follow the [Conventional Commits](https://www.conventionalcommits.org/) specification.**

### Format
```text
<type>(<scope>): <subject>
```

### Types
| Type       | Description                                             | Version Bump |
|:-----------|:--------------------------------------------------------|:-------------|
| `feat`     | New feature                                             | **Minor**    |
| `fix`      | Bug fix                                                 | **Patch**    |
| `perf`     | Performance improvement                                 | **Patch**    |
| `docs`     | Documentation only                                      | None         |
| `style`    | Formatting                                              | None         |
| `refactor` | Code change that neither fixes a bug nor adds a feature | None         |
| `test`     | Adding missing tests, refactoring tests                 | None         |
| `chore`    | Build process, dependency updates                       | None         |
| `ci`       | CI configuration changes                                | None         |

### Examples
*   `feat(moe): add deepep communication support`
*   `fix(checkpoint): fix async dcp`
*   `docs: update contributing guide`

### PR Descriptions

The diff already says *what* changed. The description says *why*, and it is as short as the change allows. When in doubt, cut.

A fix of one file gets two or three sentences. A larger change gets these sections, in this order, and leaves out the sections that do not apply:

*   **`## Problem`**: The root problem first, in its real scope, then its symptoms. Name the configuration where each symptom shows up, e.g. the topology, the parallelism degrees or the hardware. Skip the section only when the title is already the whole story.
*   **`## Approach`**: The decisions a reviewer cannot read off the diff: why this solution, and what you rejected. The PR of a DEP lists the key decisions and leaves the arguments to the DEP. A PR that implements a DEP links the DEP instead.
*   **`## Results`**: Only for a change that claims an effect on speed, memory or accuracy, e.g. a `perf` PR. The measurements go in one table, with the hardware and the dtype.
*   **`## Breaking Changes`**: Every change that users must react to, e.g. a renamed config key, a new required argument or a dropped default. Include it even when everything else is obvious.

Write the sections as labeled lists (see [Writing Pages](#writing-pages)).

Do not restate the diff or the DEP, and do not walk the reviewer through the behavior you just wrote. Do not paste `make lint` output or the state of the tests, and do not list what you did not test. Do not describe code you did not write.

### Attribution

Commit messages and PR descriptions carry no tooling attribution. Do not add `Co-Authored-By`
trailers for AI assistants, and do not append "Generated with ..." footers - this applies to
agents working in this repository as well. The human who opens the PR is its author and owns the
change; a tool credit only blurs who is accountable for the code.

## Pull Request Checklist

Before submitting a PR, ensure you have:

1.  [ ] Created a DEP (if the change is major). If the PR implements a DEP, added `Implemented: #<PR>` to its header.
2.  [ ] Added tests for your change.
3.  [ ] Ran `make lint` to fix formatting, imports and check for typing issues.
4.  [ ] Ran `make test` to ensure no regressions.
5.  [ ] Used a Conventional Commit title for your PR.
6.  [ ] Written a description that explains the problem and the approach (see above).

---

**Happy Hacking!** 🚀
