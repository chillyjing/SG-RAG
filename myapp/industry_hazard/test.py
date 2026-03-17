import json
import tiktoken

with open('test_result.json', 'r') as f:
    data = json.load(f)

_key = ', '.join(list(data.keys()))
_value = ', '.join(list(data.values()))
encoding = tiktoken.get_encoding("cl100k_base")
token_count = len(encoding.encode(_key))
print(f"Token count: {token_count}")
token_count = len(encoding.encode(_value))
print(f"Token count: {token_count}")
