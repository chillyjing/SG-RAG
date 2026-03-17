import csv
import json

data = []
with open('output_cn.csv', 'r') as f:
    csv_dict_reader = csv.DictReader(f)
    for row in csv_dict_reader:
        answer = eval(row['answer'])
        answer = ''.join(dic['value'] for dic in answer)
        answer = answer.split('\n\n')
        row['answer'] = [{'value':x.strip()} for x in answer if x.strip()]
        data.append(row)

with open('output.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False)