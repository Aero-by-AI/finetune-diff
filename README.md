<p align="center"><img src="docs/banner.svg" alt="finetune-diff: what a fine-tune changed, without downloading it" width="100%"></p>

<p align="center">
<img alt="no download of the model" src="https://img.shields.io/badge/model-not%20downloaded-5fe08a">
<img alt="no GPU" src="https://img.shields.io/badge/no%20GPU-only%20numpy-5fd0ff">
<img alt="models: safetensors on Hugging Face" src="https://img.shields.io/badge/models-safetensors-3a7bd5">
<a href="https://github.com/Aero-by-AI/finetune-diff/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/Aero-by-AI/finetune-diff/actions/workflows/tests.yml/badge.svg"></a>
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donate with PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chat on Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**finetune-diff** answers one question: what did this fine-tune change? Give it a model on Hugging Face and it lists the pieces and layers that differ from the base, **without downloading either model**.

```
git clone https://github.com/Aero-by-AI/finetune-diff
cd finetune-diff
pip install numpy
python finetune_diff.py ukisai/Swift-Qwen4-35B-A3B
```

That model is 113.6 GB. The answer took 54 seconds and 365 MB: 130 attention tensors moved by about 0.1%, the router is proven identical, and no difference showed up in the experts, the word tables or the vision part.

It is also a tab of [live-weights](https://github.com/Aero-by-AI/live-weights), called Fine-tune changes: one square per layer, colored by how much each part moved.

<a id="about-the-method"></a>

## About the method: exploratory experimentation

The studies and tests in this repository are done by *exploratory experimentation*: they start from an initial concept, not from ready-made theory, and follow what the experiments show. You cannot reach a completely new place with a manual that already tells you what the road is like and how it works.

So you will find fanciful names and analogies inside scientific parts, sometimes for things that already have a technical name. The name shows how the idea was explored. What supports each result is the measurements, controls and limits written next to it.

## What five comparisons said

31 December 2026, home connection, no login. The full reports are in [`examples`](examples).

| Compared | What changed | Read | Time |
|---|---|---|---|
| [Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) | 78 of 1,466 tensors: only the ones that write into the running state (`o_proj`, `out_proj`, `down_proj`), only layers 8 to 33 | 56 MB | 21 s |
| [Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) | 130: attention in all 40 layers, about 0.1% | 365 MB | 54 s |
| [Qwen4-35B-A3B-Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound) | 331: attention, experts and shared expert in all layers, and the output word table | 210 MB | 33 s |
| [Uni-Merge, 10 in 1](https://huggingface.co/inclusionAI/Uni-Merge-Qwen4-35B-A3B-General-10in1) | 807: almost everything except the vision part, the router and the n-gram table | 431 MB | 73 s |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) today against its release | 31: only the draft head (MTP), replaced on 7 December | 7 MB | 8 s |

In all four fine-tunes the router keys of the 40 layers are proven identical to the base. The picks can still differ, because what reaches the router changed.

The last row matters for the others. Two of these fine-tunes still carry the MTP weights of the release, so a plain comparison would blame them for a change that Qwen made. The tool looks at the history of the base and reports those tensors apart.

## The answers

| Answer | Meaning |
|---|---|
| changed | a different number was read |
| same as an earlier version of the base | the base was updated after this model was made |
| proven identical | same file hash, same stored blocks, or every byte in doubt was read |
| no difference in what was read | not a proof. `--full` reads the rest |

## How it can know without downloading

Hugging Face stores files as blocks cut by content, and shares a block between files that contain it. The map of a file is public and small. Where two models are built from the same blocks, they are the same, and nothing has to be read. Different blocks prove nothing, because sharing is not guaranteed, so there the tool reads the numbers on both sides: all of them up to 1 MB per tensor, and 3 or 9 places of 64 KB above that.

## Options

Needs Python 3.10 or newer. `git` is optional and gives the history of the base.

```
python finetune_diff.py MODEL [--base MODEL] [--only REGEX] [--full] [--json FILE] [--progress]
```

- `MODEL` is `owner/model`, `owner/model@revision`, or the address of the page.
- `--base`: without it, the base named on the page of the model is used.
- `--only 'layers\.3\.'`: only the tensors whose name matches.
- `--full`: reads every byte in doubt. This can be many gigabytes; use it with `--only`.
- `--json report.json`: the result tensor by tensor.
- `--progress`: prints the progress as lines, for a program that calls this one.
- LoRA adapters: lists the pieces the adapter touches, without measuring how strong it is.
- Gated models: set `HF_TOKEN`. It is sent only to huggingface.co. Not tried with a gated model yet.

Exit code: 0 no difference found, 1 something differs, 2 error.

## Limits

- It says where the numbers moved, not what the model does differently.
- The percentages come from the places read. In one model the output table moves between 5% and 42% depending on the rows, so the range is shown next to the middle value.
- A small edit inside a large tensor can fall between the places read. The answer is then "no difference in what was read", never "identical".
- Only safetensors in BF16, F16 and F32 get percentages. Other formats are compared byte by byte, and quantized copies are listed as not compared. For two GGUF files on disk there is [gguf-diff](https://github.com/Aero-by-AI/gguf-diff).
- Without `git` installed, the history of the base comes from an address that is often rate limited. The report says so when it could not be checked.
- System proxy settings are not used.

## Checked

- 228 tensors from the four fine-tunes, picked at random up to 6 MB each, were read in full by a separate script: every "changed" and every "proven identical" was right.
- `python tests.py` runs without network: 1,500 invented files with edits, repeated and swapped blocks, looking for one changed tensor called identical.
- The real comparisons ran on Windows 11 with Python 3.14, on Qwen4-35B-A3B and Qwen3-4B. The tests without network also run on Linux. macOS and other model families should work and were not tried.

## Related work

- [hf-fetch-model](https://crates.io/crates/hf-fetch-model) (`hf-fm diff`): compares names, formats and shapes of two remote models, not the numbers.
- [Abliterlitics](https://github.com/dreamfast/abliterlitics): compares a base with its abliterated copies in depth, on downloaded models.
- [Xet](https://huggingface.co/docs/xet/index): the public description of how Hugging Face stores files in blocks. This tool only reads the map.

## Other tools by Josué Iñaki Pico (Aero-by-AI)

- [live-weights](https://github.com/Aero-by-AI/live-weights): edit the weights of a model while it is running.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): the editing methods as a small numpy library.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): look inside every expert of a GGUF model without loading it.
- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): see the weights of a model as shapes.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): read everything a GGUF file says about a model, and compare two files.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): breakpoints for a language model that is already running.
- [partial-load](https://github.com/Aero-by-AI/partial-load): decide how much of a model is really loaded, while it runs.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): test your tests by damaging the model on purpose.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): what changed between two GGUF files, tensor by tensor.
- [qwen4-reversed](https://github.com/Aero-by-AI/qwen4-reversed): Qwen4-35B taken apart, piece by piece.

## Credits

**finetune-diff** is created and maintained by [Josué Iñaki Pico (Aero-by-AI)](https://github.com/Aero-by-AI). The models compared belong to their authors, linked in the table.

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), Bitcoin network only:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Send more than 0.000005 BTC: smaller amounts may not be credited.

**USDT, BNB Smart Chain (BEP20) only:**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Send more than 0.01 USDT: smaller amounts may not be credited.

**USDT, Tron (TRC20) only:**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Send more than 0.01 USDT: smaller amounts may not be credited.

## License

[MIT](LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI).
