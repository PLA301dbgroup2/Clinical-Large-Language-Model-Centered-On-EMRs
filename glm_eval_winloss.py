#%%
import requests
import json
import pdb
from requests.packages.urllib3.exceptions import InsecureRequestWarning
requests.packages.urllib3.disable_warnings(InsecureRequestWarning)
import random
from retrying import retry
import openai
import os
import random
import openai
import json
from tqdm import tqdm
import multiprocessing
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor
import random
import re
from pathlib import Path

# os.environ["http_proxy"] = "https://open.bigmodel.cn/api/paas/v4/"
# os.environ["https_proxy"] = "https://open.bigmodel.cn/api/paas/v4/"

API_KEY = ""
openai.api_key = API_KEY

class GPT4:
    def __init__(self) -> None:
        self.key_ind = 0
        self.init_api_keys()
        self.max_wrong_time = 5

    def init_api_keys(self):
        self.keys = []
        with open('gpt4key.txt', encoding="utf-8", mode="r") as fr:
            for l in fr:
                cols = l.split('---')
                if len(cols[0]) < 45 or len(cols[0]) > 55:
                    continue
                if len(cols) == 1:
                    cols.append('None')
                self.keys.append((cols[0],cols[1]))
        self.wrong_time = [0]*len(self.keys)
        random.shuffle(self.keys)
    
    def get_api_key(self):
        self.key_ind =  (self.key_ind + 1) % len(self.keys)
        return self.keys[self.key_ind]

    def call(self, content, args = {}, showkeys = False):
        api_key, organization = self.get_api_key()
        if showkeys:
            print(api_key, organization)
        if organization == 'None':
            organization = ''
        url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
            "OpenAI-Organization": organization,
        }
        parameters = {
            "model": 'glm-4',
            "messages": [{'role': 'user', 'content': content}],
            **args,
        }
        response = requests.post(
            url,
            headers=headers,
            json=parameters
            # verify=False
        )
        response = json.loads(response.content.decode("utf-8"))
        # pdb.set_trace()
        if 'error' in response:
            self.wrong_time[self.key_ind] += 1
            if self.wrong_time[self.key_ind] > self.max_wrong_time:
                print(response)
                # print(f'del {self.keys[self.key_ind]}')
                # del self.keys[self.key_ind]
                # del self.wrong_time[self.key_ind]
            assert False, str(response)
        return response['choices'][0]['message']['content']
    
    def test(self):
        for _ in range(len(self.keys)):
            try:
                print(self.call('你好',showkeys=True))
            except Exception as e:
                print(e)
    
    @retry(wait_fixed=200, stop_max_attempt_number=10)
    def retry_call(self, content, args = {}):
        return self.call(content, args)
        

def loadjsonl(file_name):
    data = []
    with open(file_name) as f:
        for idx, line in enumerate(f.readlines()):
            single_data = json.loads(line)
            # if single_data.get("id", 999) == 999:
            single_data["id"] = str(idx)
            data.append(single_data)
    # pdb.set_trace()
    return data

def list_jsonl_files(directory):
    path_list = []
    path = Path(directory)
    for file in path.rglob('*.jsonl'):
        path_list.append(file)
    return path_list

def parse_classification_cot(review):
    try:
        label_content = review.strip()
        label = re.findall(r'Assistant 1 is ([bB]etter than|`[bB]etter than`|[wW]orse than|`[wW]orse than`|[eE]qual to|`[eE]qual to`) Assistant 2', label_content)
        if len(label):
            label = label[-1].strip('`').lower()
            if label == 'better than':
                return [10, 0]
            elif label == 'worse than':
                return [0, 10]
            else:
                return [5, 5]

        label = re.findall(r'Assistant 2 is ([bB]etter than|`[bB]etter than`|[wW]orse than|`[wW]orse than`|[eE]qual to|`[eE]qual to`) Assistant 1', label_content)
        if len(label):
            label = label[-1].strip('`').lower()
            if label == 'better than':
                return [0, 10]
            elif label == 'worse than':
                return [10, 0]
            else:
                return [5, 5]
        
        if re.search(r'are equal in', label_content):
            return [5, 5]
            
        print('error', review)
        return [-1, -1]
    except Exception as e:
        print(e)
        print('error', review)
        return [-1, -1]

eval_prompt = """[Question]
{}
[End of Question]

[Golden Reference]
{}
[End of Golden Reference]

[Assistant 1]
{}
[End of Assistant 1]

[Assistant 2]
{}
[End of Assistant 2]

[System]
We would like to request your feedback on the two AI assistants in response to the user question displayed above.
Requirements: The response should be to the point and adress the problem of user. The description of symptoms should be comprehensive and accurate, and the provided diagnosis should be the most reasonable inference based on all relevant factors and possibilities. The treatment recommendations should be effective and reliable, taking into account the severity or stages of the illness. The prescriptions should be effective and reliable, considering indications, contraindications, and dosages.
Please compare the performance of their responses base on the [Golden Reference]. You should tell me whether Assistant 1 is `better than`, `worse than`, or `equal to` Assistant 2.
Please first compare their responses and analyze which one is more in line with the given requirements.
In the last line, please output a single line containing only a single label selecting from `Assistant 1 is better than Assistant 2`, `Assistant 1 is worse than Assistant 2`, and `Assistant 1 is equal to Assistant 2`."""

model_b = 'qwen1.5-32b-chat'
model_a = 'jiutian0616-task3-rewrite'

file_type = './new.jsonl'
file_type_str = file_type.replace('/','_').replace('.','_')
task_dir = f'{file_type_str}-{model_a}_vs_{model_b}'
save_dir = f'tmp_data/{task_dir}'
gpt = GPT4()
retry_time = 3

wrongtime = 0
def write_piece_order_data(d):
    save_path = os.path.join(save_dir, str(d['id']) + ".json")
    if os.path.exists(save_path):
        return -1
    scores = []

    for _ in range(retry_time):
        try:
            query = eval_prompt.format(d['input'],d['reference'], d['model_a'],d['model_b'])
            res = gpt.retry_call(query)
            ascore,bscore = parse_classification_cot(res)
            if ascore != -1:
                scores.append((ascore,bscore))      
                break
        except Exception as e:
            print(e)
            pdb.set_trace()
            raise Exception('match miss')
        
    for _ in range(retry_time):
        try:
            query = eval_prompt.format(d['input'],d['reference'],d['model_b'],d['model_a'])
            res = gpt.retry_call(query)
            bscore,ascore = parse_classification_cot(res)
            if ascore != -1:
                scores.append((ascore,bscore))      
                break
        except Exception as e:
            print(e)
            raise Exception('match miss')
        
    d['scores'] = scores
    d['model_a_name'] = model_a
    d['model_b_name'] = model_b
    d['ChatGPT_response_0'] = res
    d['ChatGPT_qeury_0'] = query
    with open(save_path, mode="w", encoding="utf-8") as fw:
        json.dump(d, fw, ensure_ascii=False,indent=2)
    return
def deduplicate(data,finished):
    idset = set()
    for da in finished:
        idset.add(da['id'])

    dedup_data=[]
    for da in data:
        if da['id'] not in idset:
            dedup_data.append(da)

    return dedup_data

def merge_files(save_dir):
    _, _, filenames = [i for i in os.walk(save_dir)][0]
    json_files = [f for f in filenames if f.endswith('.json')]
    res = []
    for file_path in json_files:
        full_path = os.path.join(save_dir, file_path)
        try:
            with open(full_path, 'r', encoding="utf-8") as f:
                da = json.load(f)
            if 'ChatGPT_response_0' not in da:
                os.remove(full_path)
                continue
            res.append(da)
        except Exception as e:
            print(str(e))
            if 'Expecting value' in str(e):
                os.remove(full_path)
    return res

import copy
def compute_score(data):
    all_score = {'model_a':model_a,'model_b':model_b,'win':0,'tie':0,'loss':0}
    for da in data:
        scores = da['scores']
        ascore = scores[0][0] + scores[1][0]
        bscore = scores[0][1] + scores[1][1]
        if ascore > bscore:
            all_score['win'] += 1
        elif bscore > ascore:
            all_score['loss'] += 1
        else:
            all_score['tie'] += 1

    for k,v in copy.deepcopy(list(all_score.items())):
        if isinstance(v,int):
            all_score[k+'_rate'] = v / len(data)
    print(all_score)
    return all_score

if __name__ == '__main__':
    num_process = 5
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        print("Path created at", save_dir)
        
    finished_data = merge_files(save_dir)
    print(f'finished_data: {len(finished_data)}')

    def load_data(data_path_a, data_path_b):
        data_a = loadjsonl(data_path_a)
        data_b = loadjsonl(data_path_b)
        assert len(data_a) == len(data_b), f'{len(data_a)},{len(data_b)}'
        id2b = {}
        for idx, da in enumerate(data_b):
            id2b[da["id"]] = da
        data = []
        for idx, da in enumerate(data_a):
            da['model_a'] = da['output']
            da['model_b'] = id2b[da["id"]]['output']
            data.append(da)  
        return data

    # data_path_1 = f'data/{task_name}/{model_a}.json'
    
    data = load_data(f'./generate_data/{model_a}/{file_type}',\
                     f'./generate_data/{model_b}/{file_type}',)
    print(f"read data:{len(data)}")

    # data = deduplicate(data,finished_data)
    print(f"{len(data)} to be processed")
    random.shuffle(data)
    
    with ThreadPoolExecutor(max_workers=num_process) as executor:
        results = list(tqdm(executor.map(write_piece_order_data, data), total=len(data), desc="Processing samples", unit="sample"))

    print(f'finish_')
    finished_data = merge_files(save_dir)
    print(len(finished_data))
    res = compute_score(finished_data)
    with open(f'results/{task_dir}.json','w') as fw:
        json.dump(res,fw,ensure_ascii=False,indent=2)
    


