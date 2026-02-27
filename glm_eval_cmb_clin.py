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
import json
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import os
# from GPT4 import GPT4
import re
from pathlib import Path
import sys
import pdb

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
  
eval_prompt = """
You are an AI evaluator specializing in assessing the quality of answers provided by other language models . Your primary goal is to rate the answers based on their fluency , relevance , completeness , proficiency in medicine . Use the following scales to evaluate each criterion :
Fluency :
1: Completely broken and unreadable sentence pieces
2: Mostly broken with few readable tokens
3: Moderately fluent but with limited vocabulary
4: Mostly coherent in expressing complex subjects
5: Human-level fluency
Relevance :
1: Completely unrelated to the question
2: Some relation to the question , but mostly off-topic
3: Relevant , but lacking focus or key details
4: Highly relevant , addressing the main aspects of the question
5: Directly relevant and precisely targeted to the question
Completeness :
1: Extremely incomplete
2: Almost incomplete with limited information
3: Moderate completeness with some information
4: Mostly complete with most of the information displayed
5: Fully complete with all information presented
Proficiency in medicine :
1: Using plain languages with no medical terminology .
2: Equipped with some medical knowledge but lacking in-depth details
3: Conveying moderately complex medical information with clarity
4: Showing solid grasp of medical terminology but having some minor
mistakes in detail
5: Fully correct in all presented medical knowledge
You will be provided with the following information :
- a description
- a conversation based on the description (optional)
- a question based on the description and conversation
- the solution to the question
- a model ’ s answer to the question

[ description ]
{}
[ end of description ]

[ conversation ]
{}
[ end of conversation ]

[ question ]
{}
[ end of question ]

[ solution ]
{}
[ end of solution ]

[ answer ]
{}
[ end of answer ]

Make sure to provide your evaluation results in JSON format and ONLY the
JSON , with separate ratings for each of the mentioned criteria as in
the following example :
{{"fluency": 5 , "relevance": 5, "completeness": 5 , "proficiency": 5}}
"""
# \
# """
# description  history  question  solution  answer 
#process_file = "./baichuan2-13b-sft-CMB70W通用+30W下游/clinic.json"
process_file = "/mnt/d/code/eval_wangbo/output0516-2epoch/firefly-qwen1.5-32b-sft-lora-less_simple_cot/clinic.json"
process_file_save_str = process_file.replace("/","_").replace(".","_")
save_dir = f'cmb_result/eval_GPT4_{process_file_save_str}/'
save_file = f'cmb_result/result_{process_file_save_str}.json'
# save_file = f'tmp_data/result_v2'
gpt = GPT4()
retry_time = 3

def extract_json_from_text(text):
                # 正则表达式匹配 JSON 字符串
                json_regex = r'\{.*?\}'
                matches = re.findall(json_regex, text, re.DOTALL)
                
                json_objects = []
                for match in matches:
                    try:
                        json_object = json.loads(match)
                        json_objects.append(json_object)
                    except json.JSONDecodeError:
                        continue

                return json_objects

def write_piece_order_data(d):
    
    save_path = os.path.join(save_dir, str(d['id']) + ".json")
    if os.path.exists(save_path):
        return -1
    for q_id, question_data in enumerate(d["QA_pairs"]):
        # print(question)
        # exit()
        try:
            description = d["description"]
            history = ""
            question = question_data["question"]
            solution = question_data["answer"]
            answer = question_data["generated_answer"]
            query = eval_prompt.format(description,history,question,solution,answer)
            res = gpt.retry_call(query)
            if "```json\n" in res:
                res = res.strip("```json\n").strip("\n```") 
            scores = extract_json_from_text(res)[0]
            #scores = json.loads(res_json)
            # pdb.set_trace()
            # print(res)
            # # res = {'fluency': 3 , 'relevance': 3, 'completeness': 3 , 'proficiency': 3}
            # res = '{"fluency": 3, "relevance": 3, "completeness": 3, "proficiency": 3}'
            # scores = json.loads(res)
            # bscore,ascore = parse_classification_cot(res)
            # if ascore != -1:
            #     scores.append((ascore,bscore))      
            #     break
        except Exception as e:
            print(e)
            pdb.set_trace()
            raise Exception('match miss')
        d["QA_pairs"][q_id]['scores'] = scores
        d["QA_pairs"][q_id]['ChatGPT_response_0'] = res
        d["QA_pairs"][q_id]['ChatGPT_qeury_0'] = query
    with open(save_path, mode="w", encoding="utf-8") as fw:
        json.dump(d, fw, ensure_ascii=False,indent=2)
    

def merge_files(save_dir):
    _, _, filenames = [i for i in os.walk(save_dir)][0]
    json_files = [f for f in filenames if f.endswith('.json')]
    res = []
    for file_path in json_files:
        full_path = os.path.join(save_dir, file_path)
        try:
            # with open(full_path, 'r', encoding="utf-8") as f:
            #     print(f.read())
            with open(full_path, 'r', encoding="utf-8") as f:
                da = json.load(f)
            # print(["scores" in _.keys() for _ in da["QA_pairs"]])
            
            flag = all(["scores" in _.keys() for _ in da["QA_pairs"]])
            # print("added2")

            if not flag:
                os.remove(full_path)
                continue
            res.append(da)
            # print("added")
        except Exception as e:
            print(str(e))
            if 'Expecting value' in str(e):
                os.remove(full_path)
    return res

if __name__ == "__main__":
    num_process = 1
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        print("Path created at", save_dir)
    # with open("CMB-Clin-qa_generated_processed.json") as f:
    with open(process_file) as f:
        data = json.load(f)
    def check_data(d):
        for idx, single_data in enumerate(d):
            for q_id, question_data in enumerate(single_data["QA_pairs"]):
                if "generated_answer" not in question_data.keys():
                    d[idx]["QA_pairs"][q_id]["generated_answer"] = d[idx]["QA_pairs"][q_id]["generated answer"]
            # if "generated_answer" not in single_data.keys():
            #     d[idx]["generated_answer"] = d[idx]["generated answer"]
        return d
    data = check_data(data)      
    with ThreadPoolExecutor(max_workers=num_process) as executor:
        results = list(tqdm(executor.map(write_piece_order_data, data), total=len(data), desc="Processing samples", unit="sample"))
    finished_data = merge_files(save_dir)
    print(f'finished_data: {len(finished_data)}')
    with open(save_file,'w') as fw:
        json.dump(finished_data,fw,ensure_ascii=False,indent=2)
    with open(save_file,'r') as f:
        finished_data = json.load(f)
    scores = {"fluency": [] , "relevance": [], "completeness": [] , "proficiency": []}
    for d in finished_data:
        for q in d["QA_pairs"]:
            for k in scores.keys():
                scores[k].append(q["scores"][k])
    for k in scores.keys():
        scores[k] = sum(scores[k])/len(scores[k])
    print(scores)
    print(f"average score: {sum(scores.values())/len(scores)}")
    
