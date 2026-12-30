# UTF-8 lexical tokenizer

A small, rule-based UTF-8 tokenizer implemented in C11, C++17 and Python 3.9+.
Each library can run independently. Keep the common directory alongside the
language directories so that all three use the same Unicode 15.0.0 categories.
There are no network calls, third-party packages or model files.

## Try it

Run these commands from the extracted project directory in a POSIX shell.
Python works immediately. The native builds use Make and C and C++ compilers.

~~~sh
printf 'Café costs $3.50!\n' | python3 python/tokenizer.py
make lexical
printf 'Café costs $3.50!\n' | ./build/tokenizer-c
printf 'Café costs $3.50!\n' | ./build/tokenizer-cpp
~~~

Each command that reads the sample emits the same JSON Lines.

~~~jsonl
{"kind":"word","start":0,"end":5,"text":"Café"}
{"kind":"word","start":6,"end":11,"text":"costs"}
{"kind":"symbol","start":12,"end":13,"text":"$"}
{"kind":"number","start":13,"end":17,"text":"3.50"}
{"kind":"punct","start":17,"end":18,"text":"!"}
~~~

Offsets count UTF-8 bytes from zero. The start is included and the end is
excluded. Café occupies five bytes because é takes two. Add **--keep-space**
to include every whitespace run. Joining the resulting text fields in order
then reproduces the original input, including line endings and embedded NULs.

~~~sh
python3 python/tokenizer.py --keep-space < input.txt > tokens.jsonl
~~~

All commands read standard input through EOF. Malformed UTF-8 produces a
diagnostic with the first bad sequence's byte offset and no token output.
Exit codes are 0 for success, 2 for usage or UTF-8 errors, and 1 for detected
read, write or memory failures. Split records at LF bytes when parsing JSONL.

## Token rules

| Kind | Rule |
| --- | --- |
| word | A letter or underscore starts a word. Letters, combining marks, decimal digits and underscores can follow. A straight apostrophe or right single quotation mark joins a preceding letter or mark to a following letter, as in don't and l’été. |
| number | A run of Unicode decimal digits, optionally followed by a period and more digits. Signs are separate. The final period in 3.50. is punctuation. |
| space | One run of Unicode whitespace, skipped by default. Includes tabs, line breaks and nonbreaking spaces. |
| punct | One remaining Unicode punctuation character. |
| symbol | One Unicode symbol, such as a currency sign or an emoji code point. |
| other | One remaining code point, including a standalone combining mark, a joiner or a NUL byte. |

The tokenizer preserves spelling and case. It uses neither normalization nor
language-specific word dictionaries. Adjacent Chinese letters can form a
single word. Joined emoji may span multiple tokens. This lexical module produces
text spans and has no trained vocabulary, subword merges or model token IDs.
The command-line programs buffer their input in memory. The C++ version
also holds the token vector in memory.

## Use a library

### Python

Run from the project root. The generator accepts a string or UTF-8 bytes.
The text field is ready to use. For slicing by offset, slice encoded bytes.

~~~python
from python.tokenizer import tokenize

data = "We'll meet at 3.30.".encode("utf-8")
tokens = list(tokenize(data, keep_space=True))
assert b"".join(t.text.encode("utf-8") for t in tokens) == data
print([t.text for t in tokens if t.kind == "word"])
~~~

### C11

Compile your program with c/tokenizer.c. The library takes a pointer and
length, validates the whole buffer, and calls the supplied callback for
each token. The callback can stop the scan by returning a nonzero value.
Keep the input stable for the duration of the call.

~~~c
#include "c/tokenizer.h"
#include <stdio.h>

static int show(tk_token token, void *context)
{
    const char *input = context;
    size_t length = token.end - token.start;
    if (fwrite(input + token.start, 1, length, stdout) != length)
        return 1;
    return putchar('\n') == EOF;
}

int main(void)
{
    char input[] = "We'll meet at 3.30.";
    size_t bad = 0;
    return tk_tokenize(input, sizeof input - 1, 0, show, input, &bad) != TK_OK;
}
~~~

### C++17

Include the header directly. Tokens store offsets. Keep the original string
alive while using a text view. Invalid input throws tokenizer::InvalidUtf8
with an offset field.

~~~cpp
#include "cpp/tokenizer.hpp"
#include <iostream>

int main()
{
    const std::string input = "We'll meet at 3.30.";
    for (const auto &token : tokenizer::tokenize(input))
        std::cout << token.text(input) << '\n';
}
~~~

## Check the snapshot

~~~sh
sha256sum -c SHA256SUMS
make test-lexical
~~~

The checksum command is optional and checks the original snapshot before
edits. The test runner builds both native programs and compares all three
CLIs with 14 labeled fixtures in two modes, 11 malformed inputs, two
argument checks and a reproducible round-trip test per implementation.
Use **make clean** to remove the built executables.

The shared classification table is already included. To reproduce it, use
**python3.12 tools/generate_categories.py** with Unicode database 15.0.0.
The data notice is in common/UNICODE-NOTICE.txt. The generated table contains
only the boundaries where a character category changes.
