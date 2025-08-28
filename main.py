import sys
from typing import List
import ebooklib
from ebooklib import epub
from openai import OpenAI
import tiktoken

client = OpenAI()
tokenizer = tiktoken.get_encoding("o200k_base")


def find_payload(txt: str) -> str:
  start_html = txt.find('```html')
  start_xhtml = txt.find('```xhtml')

  if start_html == -1 and start_xhtml == -1:
    print(txt)
    raise(ValueError('html not found'))

  start = 0
  if start_html > start_xhtml:
    start = start_html + len('```html')
  elif start_xhtml > start_html:
    start = start_xhtml + len('```xhtml')
  
  end = txt.find('```', start)
  return txt[start:end].strip()


# TODO: add retry
def translate_chunk(txt: str, model: str, dest_language: str):
  prompt = f'''Translate only the text from the following XHTML document into {dest_language}. Leave all XHTML tags unchanged

  {txt}

  ```xhtml
'''
  stream = client.chat.completions.create(
    messages=[{"role": "user", "content": prompt}],
    model=model,
    temperature=0,
    top_p=1,
    max_tokens=15000,
    stream=True,
  )
  results = []
  print('='*80)
  for chunk in stream:
    if chunk.choices[0].delta.content is not None:
        results.append(chunk.choices[0].delta.content)
        print(chunk.choices[0].delta.content, end="")
  if len(results) == 0:
     return ""
  result = "".join(results) 
  return find_payload(result.strip())

def translate(text: str, model: str, dest_language: str):
  n_tokens = len(tokenizer.encode(text))
  if n_tokens < 15000:
    return translate_chunk(text, model, dest_language)
  
  n_splits = 2
  while n_tokens / n_splits > 15000:
    n_splits += 1

  max_chunk_size = n_tokens // n_splits

  chunks: List[List[str]] = [[] for _ in range(n_splits)]
  chunk_n_tokens = 0
  chunk_idx = 0
  parts = text.split("<p>")
  for part in parts:
    chunk_n_tokens += len(tokenizer.encode(part))
    chunks[chunk_idx].append(part)
    if chunk_n_tokens >= max_chunk_size:
      chunk_n_tokens = 0
      chunk_idx += 1
  
  results = []
  for chunk in chunks:
    txt = "<p>".join(chunk)
    res = translate_chunk(txt, model, dest_language)
    results.append(res)

  return "<p>".join(results)

def main():
  if len(sys.argv) != 3:
    print("usage: python main.py infile outfile")
  src_path = sys.argv[1]
  out_path = sys.argv[2]

  book = epub.read_epub(src_path)

  for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
    txt = str(item.content)
    tokens = tokenizer.encode(txt)
    print(f"# {item.file_name}, tokens: {len(tokens)}")
    res = translate(txt, 'gpt-4.1', 'Russian')
    item.content = bytes(res, 'utf-8')
    print("")
    epub.write_epub(out_path, book, {})

  epub.write_epub(out_path, book, {})
  print("*"*80)
  print("DONE")

if __name__ == '__main__':
  main()