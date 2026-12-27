# Muse Glimmer 1.5 on ROCm: the packed engine

Since 0.6.0, Muse Glimmer 1.5 30B runs on an engine of its own, written for
the 4-bit weights Meta trained and for Meta's block drafter. On an R9700, one
request decodes at about 234 tok/s, where ZINC's ordinary engine reaches 34, eight
at 818 in all instead of 54, and a prompt of 129,000 tokens is read in 51 seconds,
where the ordinary engine needs four minutes for 104,000. The 16 GB RX 9070 XT
runs it too, with the same context of 524,288 tokens
([On a 16 GB card](#on-a-16-gb-card)).

It rounds differently from the ordinary engine, so a reply can have other words
than one from 0.5.1. It is no less accurate: over nine texts it is slightly closer to
Meta's full-precision model ([Accuracy](#accuracy)). `ZINC_GLIMMER_PACKED=0` goes
back to the ordinary engine, with one slot of 131,072 tokens, or of 114,688 on a
16 GB card.

## Set it up

Pull the model and start a server:

```bash
zinc model pull muse-glimmer-30b-q4k-m
zinc serve --model-id muse-glimmer-30b-q4k-m --port 9090
```

The pull installs the model (15.7 GB) and Meta's drafter (1.9 GB, Apache 2.0) as
`dflash.gguf` beside it. An installation from an earlier build gets the drafter with
the next pull, and until then the log says so. For a model given with `-m`, name the
drafter's file with `ZINC_DFLASH=/path/to/file.gguf`. Without a drafter the engine still
runs, a token at a time, at 45 tok/s.

Builds after 0.6.0 also install Meta's picture encoder (1.7 GB) as `vision.gguf`, for
[pictures](#pictures). `ZINC_VISION_FILE` names its file for a model given with `-m`.

The log then says `Block drafter loaded: trees of up to 63 drafts a cycle`,
`Muse Glimmer 1.5, packed 4-bit weights: 4 slot(s) of 524288 tokens, 256 rows a
pass` and `KV cache: q8, 6760 bytes a token`.

## Context and memory

A slot takes 126 MB, and 6.8 KB for each token of context. Without `-c` every
slot gets 524,288 tokens, or as many as the card can hold of one text; a `-c` that
does not fit is refused with the largest that does. The model was trained to
1,048,576. On a 32 GB card with nothing else running:

| Options                   | Context of a slot | VRAM held             |
| ------------------------- | ----------------- | --------------------- |
| none (4 slots)            | 524,288           | 29.3 GiB              |
| `--parallel 8`            | 524,288           | 15.6 GiB at the start |
| `--parallel 1`            | 524,288           | 19.0 GiB              |
| `--parallel 1 -c 1048576` | 1,048,576         | 22.3 GiB              |
| `--parallel 8 -c 16384`   | 16,384            | 17.3 GiB              |

Eight slots of 524,288 tokens do not fit, so they
[share the memory](#several-requests).

0.6.0 took twice as much for a token and gave a slot 262,144 tokens
([Accuracy](#accuracy)).

A conversation's next prompt goes on from where the last one ended in its slot. A
conversation that loses its slot to another request, such as a chat title, a
subagent's task or a second chat, is set aside in system memory, and its next turn
brings it back into any slot instead of reading it again: 6.8 KB for each token, and
72 to 126 MB for the sliding windows at its end.
[Conversations that take turns](ROCM_AGENT_CONTEXT.md#conversations-that-take-turns)
has the times and how much memory this may take. What is set aside has those windows
only at the end of the last prompt. After a reply of more than about 1,800 tokens, the
next turn therefore reads that reply again, but nothing before it. A conversation that
still has its slot does not.

## On a 16 GB card

The weights, the drafter and a text of up to 180,224 tokens fit an RX 9070 XT
together (81,920 in 0.6.0). A longer text takes the place of weights: one matrix after
another moves to system memory, and in every pass the card fetches those over PCIe
while it computes with the others. That changes no bit of a result.

| Text in tokens | Prompt, tok/s | Reply, tok/s | Matrices fetched, of 52 |
| -------------: | ------------: | -----------: | ----------------------: |
|            168 |         3,364 |          194 |                       0 |
|         14,535 |         3,752 |          202 |                       0 |
|         35,764 |         3,500 |          186 |                       0 |
|         68,813 |         3,156 |          165 |                       0 |
|        114,155 |         2,802 |          192 |                       0 |
|        206,118 |         2,344 |          135 |                       6 |
|        334,903 |         1,875 |           80 |                      18 |

Measured on 2026-12-27 with ROCm 10.2.0 over PCIe 4.0 x16, which brings 28.7 GB/s: one
greedy request with the drafter, ZINC's documentation and source code as the text, and
500 tokens of a story that has nothing to do with it as the reply. A reply that quotes
the text is faster, at up to 1,400 tok/s. The ordinary engine writes 34 tok/s on this
card, with a context of 114,688 tokens. In other texts, of 15,000 to 447,194 tokens,
three planted codes were all recalled.

- **PCIe.** Fetching a matrix takes 2.4 ms on this link, and a pass without any
  about 24 ms, so the first 9 or so arrive while the card computes anyway. A slower
  link brings fewer of them for free, and each further one costs more.
- **System memory.** 4.5 GB are taken at the start, for every matrix that texts can
  push out and for the vocabulary's tables. With less than 12 GB available the context
  ends where the weights would have to go.
- **Other programs.** What a desktop holds of the card is left to it, and a quarter
  more. With 1 GB in use, 3 matrices make room for a short text, which costs nothing,
  and the context is 516,096 tokens. With 2.5 GB it is 33 matrices, a third of the
  speed, and 204,800 tokens.

`-c` takes up to 679,936 tokens.

## Several requests

Four requests run at the same time, or up to eight with `--parallel 8`; others wait for
a slot. A long prompt does not hold up the rest: it is read for 0.3 seconds at a time
and makes way for replies and for shorter prompts, as
[Qwen4's](ROCM.md#qwen4-35b-a3b) is.

Where the card cannot hold every slot's whole context, as with 16 GB or with eight
slots of 524,288 tokens, the slots share its memory. A slot takes 178 MB when a text
comes to it (124 for the sliding windows, 54 for the scales of 524,288 tokens) and 55 MB
for every 8,192 tokens of it. So one conversation can have nearly all of the memory, or
several shorter ones can run side by side. When it runs out,

1. conversations that wait for their next turn move to system memory, and come back with
   that turn;
2. weights make room, as they do [for one long text](#on-a-16-gb-card), and even before
   conversations as long as fetching them costs no time;
3. a prompt that still finds no room waits for a reply to end, while shorter ones may go
   before it;
4. of replies that outgrow all there is, the youngest makes way. Its text moves to
   system memory, and it goes on from there as soon as there is room.

None of this changes a word of a reply.

On an RX 9070 XT, conversations whose text is already read, and that all ask for a story
of 400 tokens at the same time (2026-12-27):

| Conversations | Tokens of text in each | Each, tok/s | Together, tok/s | Matrices fetched |
| ------------: | ---------------------: | ----------: | --------------: | ---------------: |
|             1 |                    170 |         208 |             199 |                0 |
|             4 |                    170 |         168 |             588 |                0 |
|             4 |          12,565-14,670 |         133 |             490 |                0 |
|             4 |          32,500-39,703 |         142 |             505 |                9 |
|             4 |          87,112-89,928 |          60 |             201 |               29 |
|             2 |        175,843-176,841 |          74 |             134 |               23 |

First tokens come after 0.1 to 0.5 seconds. The time together includes that wait. The
short sampled requests of [Speed](#speed) get 211 tok/s one after the other, 366 two at
a time and 603 four at a time, with the same replies.

## Pictures

In builds after 0.6.0, a request can hold pictures: PNG, JPEG, WebP or GIF files as
`data:` URLs in a message ([API](API.md#pictures)), or added in the
[browser chat](RUNNING_ZINC.md#browser-chat).

```bash
echo '{"messages": [{"role": "user", "content": [
  {"type": "text", "text": "What does this invoice add up to?"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,'$(base64 -w0 invoice.png)'"}}
]}]}' | curl http://localhost:9090/v1/chat/completions -H 'Content-Type: application/json' -d @-
```

A picture becomes one token for every 28 by 28 pixels, and at most 4,096 of them. A
larger one is first made smaller, to about 1,792 by 1,792 pixels. The time until the
model goes on reading, on an R9700:

| Picture       | Tokens | Encoder |
| ------------- | -----: | ------: |
| 112 x 112     |     16 |   35 ms |
| 448 x 280     |    160 |   46 ms |
| 1,008 x 560   |    720 |  137 ms |
| 1,792 x 1,792 |  4,096 |  813 ms |

- **Memory.** The encoder's weights stay in system memory, and the card fetches them for
  each picture. Only while it reads one does it need room, up to 508 MiB; where there is
  none, matrices of the model make some, as they do
  [for a long text](#on-a-16-gb-card).
- **Reuse.** A picture is part of the text that a slot holds, so the next turn of a
  conversation does not read it again. The last 256 MiB of encoded pictures also stay in
  system memory, about 10,000 tokens' worth, for other slots. A client sends all
  pictures of a conversation again with every turn; the server knows those files and
  does not decode them again.
- **Drafts** work as in any other text.
- **Not read:** videos, and pictures by a web address.

## Speed

Measured on 2026-12-26 on an R9700 at its 300 W limit with ROCm 10.2.0, sampled at
temperature 0.7, top-p 0.95 and top-k 20, with the drafter. The prompts are those of
[BetterBench](https://github.com/GGZ14/BetterBench) 26.12.1.1, sent by a client of
ours that follows its rules.

One request at a time (`--parallel 1 -c 16384`): the median of 20 replies a
category, in tok/s from the first token on. Drafts are guessed more easily in some
texts than in others. Thinking is the model's default; without it the prompt ends
with the answer already begun.

| Category                       | With thinking | Without |
| ------------------------------ | ------------- | ------- |
| Code                           | 204           | 308     |
| Reasoning                      | 195           | 140     |
| Prose                          | 176           | 117     |
| JSON                           | 273           | 400     |
| File edits                     | 301           | 333     |
| Summaries                      | 364           | 329     |
| Weighted (30/20/15/15/10/10 %) | 234           | 264     |

Several at once: 48 requests over all 29 prompts in turn, 21,063 tokens,
`--parallel 8 -c 16384`. The total counts all output tokens over the whole time,
prompts included.

| Requests at once | All, tok/s | Each, tok/s | First token |
| ---------------- | ---------- | ----------- | ----------- |
| 1                | 205        | 237         | 57 ms       |
| 2                | 355        | 217         | 86 ms       |
| 4                | 572        | 187         | 88 ms       |
| 8                | 818        | 148         | 103 ms      |

The ordinary engine decodes 160-token essays at 35, 45, 49 and 54 tok/s.

Prompts, in one slot, 256 tokens a pass, the last two with `-c 524288`:

| Prompt tokens | tok/s | First token |
| ------------- | ----- | ----------- |
| 2,207         | 3,687 | 0.60 s      |
| 6,367         | 3,587 | 1.78 s      |
| 24,343        | 3,409 | 7.15 s      |
| 64,762        | 2,993 | 21.6 s      |
| 129,408       | 2,532 | 51.1 s      |
| 255,955       | 1,948 | 131.5 s     |

Three codes hidden in each of the last two texts are found. Four further questions
about them decode at a median of 154 and 133 tok/s, and their first tokens come
after 0.08 and 0.10 s.

The ordinary engine reads prompts of 70 to 330 tokens at 810 to 1,060 tok/s and one
of 104,140 tokens at 431.

## Accuracy

Mean KL divergence from the BF16 model, 1,023 positions a text, as
`llama-perplexity --kl-divergence` counts it:

| Text                 | Packed engine | Ordinary engine |
| -------------------- | ------------- | --------------- |
| Wikipedia, 3 texts   | 0.0488        | 0.0500          |
| Code, 3 texts        | 0.0255        | 0.0255          |
| Agent transcripts, 3 | 0.0263        | 0.0281          |
| All nine             | 0.0335        | 0.0345          |

What differs from the ordinary engine:

- **Weights.** Meta's 4-bit weights have one scale and one zero point, both 16-bit
  floats, for 256 values. The GGUF's Q4_K blocks can only come near the zero
  point; the engine recovers it exactly and checks that every block has this form.
  A file with ordinary Q4_K weights, such as Glimmer 1.0's, runs on the ordinary
  engine, and the log says so.
- **Activations.** The input of every matrix is rounded to 8 bits with one scale
  for 256 values, the output head's too. The ordinary engine takes a scale for 32
  values and does not round the head's input. Meta's reference takes one scale for
  a whole token. In a trial on three of the texts that gave 0.0400, 256 values gave
  0.0316, and activations that are not rounded 0.0301.
- **Attention.** Queries, and the keys and values that the caches keep, are 8-bit
  numbers with one scale for the 128 values of a row in a head. Attention weights
  are 16-bit floats. 0.6.0 kept the rows in 16 bits as well, in twice the memory. Its
  figure for all nine texts is 0.0334; position by position, the two differ by
  0.0001 with a standard error of 0.0003. Over five of the texts, the new rows'
  results are 0.0026 away from 0.6.0's own. Most of that is chance: a change of one
  part in a million in its attention already moves them by 0.0022, because it takes
  some activations over the edge between two of their 8-bit steps.

Within the engine nothing depends on how the work is cut up: a token's result has
the same bits whether its prompt was read in one piece or continued from an earlier
turn, whether other requests run beside it, and with or without drafts. So a
request repeated with its `seed` gives the same reply on a busy server too.

## Drafts

The drafter proposes 15 positions in one pass of five small layers (3.9 ms for one
request, 6.2 for eight). Each position has 16 candidates, and a score for every
pair of neighbours. From them the engine grows a tree of the likeliest drafts for
each request. The model checks all trees in one pass of up to 64 rows, each
request's last token included. A cycle of draft and pass takes 27 ms with 16 rows
and 30 with 64; how many it gets is chosen from the drafts' chances and the times
measured so far.

Where the end of a text, eight tokens or more, occurred in it before, the text often
goes on as it did then: a file that is being edited, a function that is called again.
With one or two requests at work, such a cycle needs no drafter. The model checks up to
63 tokens copied from the earlier place, in the time of a tree of 15. After a copy that
broke off early, the next one needs a longer match. With more requests, trees make
better use of the rows.

A reply is what the model would have written without drafts, token for token, at
any temperature: a draft counts only if it is the token that the sampler draws at
its position.

## Settings

| Variable                | Effect                                                                           |
| ----------------------- | -------------------------------------------------------------------------------- |
| `ZINC_GLIMMER_PACKED=0` | Use the ordinary engine for Muse Glimmer 1.5                                     |
| `ZINC_DFLASH=FILE`      | The drafter's GGUF; `off` for none, also when `dflash.gguf` is installed         |
| `ZINC_VISION_FILE=FILE` | The picture encoder's GGUF; `off` for none, also when `vision.gguf` is installed |
| `ZINC_MTP=0`            | No drafts                                                                        |
| `ZINC_MTP_LOOKUP=0`     | No copies of earlier text as drafts                                              |
| `ZINC_PROMPT_CACHE=0`   | Read every prompt in full                                                        |
| `ZINC_PROMPT_CACHE_MB`  | System memory for conversations that have lost their slot; `0` keeps none        |
| `ZINC_PROMPT_TURN_MS`   | How long a prompt is read before replies get a turn (300); 0 reads it to its end |
| `ZINC_GLIMMER_AWAY=N`   | Fetch at least N matrices over PCIe, to try it out on any card                   |
| `ZINC_GLIMMER_TEXT_MB`  | The slots share so much memory, and no matrix makes room, to try that out        |
| `ZINC_MTP_ADAPT_LOG=1`  | Print each cycle's requests, drafts, accepted drafts and times                   |

A request can turn drafts off for itself with `enable_mtp: false`. Requests
sample with `temperature`, `top_p`, `top_k`, `repetition_penalty` and `seed`, like
[Qwen4's](ROCM.md#sampling); without a temperature they decode greedily.

## Limits

- Measured on the R9700 and the RX 9070 XT. The kernels use RDNA4's matrix
  instructions.
- A source build compiles the engine's kernels at its first start, 3 seconds more.

## How it works

`src/compute/forward_glimmer.zig` runs the passes, `src/shaders/cuda/glimmer.cu`
has the kernels.

**A pass** takes up to 256 rows, a row being one token of one text, and streams
each layer's weights from VRAM once. That alone takes about 21.5 of the 22 ms of a
one-row pass, so 16 rows cost little more than one. Rows can be a stretch of a prompt,
the last tokens of several requests, or trees of drafts.

**Launches.** Such a pass is 316 kernel launches, each in need of what the one before
it made. In order, each would begin about 2.5 µs after the last one's end. In passes
of up to 64 rows they start early instead: their blocks of threads take whatever
room there is and wait in the kernel until a counter says that it is their turn
(`take_turn`). Meanwhile they ask for the first 3 MB of the next weight matrix, since
the small launches between the products leave the memory idle. The blocks of the
products, the norms and the attention also reserve shared memory that they do not
use, so that they spread over all processors. The two feed-forward products are one
launch, whose 128 blocks stay and draw one piece of work after another. All this
saves 1.5 ms a pass. The arithmetic is in `src/compute/launch_chain.zig`; nothing in
it changes a result.

**Products** run on the 4-bit matrix instruction, which multiplies 16 rows by 16
matrix rows, 32 values deep. The 8-bit inputs go through it as two halves of 4
bits. A wave takes a panel of 16 matrix rows with their weights beside their
scales, and eight waves share one copy of the inputs in shared memory. In passes
of more than 64 rows a wave takes two panels for the feed-forward gate and up
matrices: it loads the inputs half as often, which matters because such a pass
runs into the card's power limit. The loops are assembly, written by
`tools/glimmer_loops.py`, which also checks their register use and simulates them;
change the generator, not `glimmer_loops.cu`.

**Attention** splits a row's keys into spans that depend on its position only, 128
keys each in the 39 sliding layers and up to 32 spans in the 13 global ones, and
adds the spans' partial results in order. Most passes do both in one launch
(`glimmer_attention_fold`): a group of eight waves takes a few rows of one text and
one of the two key heads, walks through all their keys and keeps the sums in
registers. In passes of up to 64 rows it takes one or two rows, which gives every
processor a group. In longer ones, which are prompts, it takes eight, so that keys and
values come from the caches once for all of them. A few rows far into a text do not make
enough groups to keep every processor busy. For them one launch computes the spans side
by side and a second one adds them up. All of these give the same bits; `foldRows` in
`src/compute/glimmer_rows.zig` has the limits.

**Rows.** A key, a value and a query are 128 whole numbers from -127 to 127 and the
scale they count in, so 16 positions of a key head take 4,096 bytes and 64 for the
scales. Before that, keys and queries are turned by a Hadamard matrix (`spread`), so
that every number is a sum of all 128 with signs. That makes their products 128 times as
large and changes nothing else about them. The largest number of a row, which decides
its scale, then stands out less from the others: the rounding error of the keys is a
third smaller (4.2 instead of 6.5 parts in 100,000 of their energy), in the same time.
Keys go through the 8-bit matrix instruction, which takes half as long as the 16-bit one
and is exact. Values become 16-bit floats first. A value that is its scale times a small
whole number would be rounded there if the scale had too many digits, so scales are
rounded up to seven of them.

**Trees.** The keys and values of a tree's rows stay in records of their own. The
next pass first copies those of the accepted rows into the caches, and gives the
drafter what it needs of them: the hidden rows that enter layers 2, 14, 26, 38
and 50. A copy is one line, not a tree. Its rows go straight into the caches, like a
prompt's, and those after the last right one are written over.

**Slots.** The sliding layers keep the last 4,096 positions in a ring, twice what
a row sees, so a text can go back a little without a copy.
`src/compute/held_text.zig` tracks what a slot's caches hold and from where a new
prompt can go on, `src/server/slot_choice.zig` which slot it goes to.

**Texts that take turns.** `src/compute/glimmer_texts.zig` keeps the texts that lost
their slot. The part of the rings that a next turn needs goes to system memory at once.
The rows of the global layers stay where they are until something is about to write over
them, and only then are they copied, 4,096 at a time (`src/compute/prompt_store.zig`).
Nothing about a row depends on its slot or on how its prompt was cut into passes, so
what comes back has the bits it left with, and a prompt can stop and go on at any
token. Where a prompt parts from another text after 1,024 tokens or more, the
beginning that both have is kept for the next one that has it too.

**Weights in system memory.** Where the caches do not fit beside the weights, the
global layers' caches are only addresses at first, and get memory in steps of 8,192
tokens as a text grows (`Pages` in `src/compute/glimmer_memory.zig`). When none is
left, the second feed-forward matrices of evenly spread layers make room, 69 MB each
(`Matrices`). Two of their places stay and take turns: while a pass reads one, the
card's copy engine fills the other with the matrix that comes next. Each launch that
reads one waits for its copy, and each copy for the launch that read the place last;
the card does that by itself, so the host still sends a whole pass at once. After a
long text, a short one gets its weights back in 50 ms.

The runtime's own use of the card counts, too: ZINC opens its queues while the rest
of the card is taken, which keeps the runtime from setting 140 MiB aside for scratch
memory that no kernel of this engine uses, and leaves hipBLAS closed (95 MiB).

**Pictures.** `src/compute/glimmer_vision.zig` runs the encoder with the kernels of
`src/shaders/cuda/glimmer_vision.cu`: 50 layers over patches of 14 by 14 pixels, which
look at windows of 32 by 32 patches in three layers of four and at the whole picture in
the fourth. Four patches then become one row of the text model. In a prompt every
token of a picture has an ID of its own, above the vocabulary, made from the picture's
content, so what a slot holds of it is found again like any other text
(`src/compute/prompt_pictures.zig`). `src/image/` decodes the files and resizes them,
with the same bytes as Pillow gives.

### Check a change

`rocm-dbg` compares the engine with itself: prompts in chunks of 1 to 256 tokens,
beside other texts, trees, a conversation that goes back and forth, texts that take
turns in too few slots, replies that make way for others, and replies with drafts and
copies, sampled and greedy. It needs a file of at least 5,000 token ids separated by
commas, and every line must end in `0 different`, also with `ZINC_GLIMMER_AWAY=20` and
with `ZINC_GLIMMER_TEXT_MB=800`, where three slots share memory for two:

```bash
ZINC_DFLASH=dflash.gguf ./scripts/zig.sh build rocm-dbg -Dbackend=rocm \
  -Doptimize=ReleaseFast -- glimmer @ids.txt model.gguf
```

For the arithmetic, score a text against reference logits with `ZINC_KL_BASE`
([codebase map](CODEBASE_MAP.md#gpu-operations)). Texts 1, 4 and 7 of the table
above have 0.048731, 0.022137 and 0.019037; an exact change gives these digits again.
