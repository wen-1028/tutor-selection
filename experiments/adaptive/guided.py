"""Exploratory option. A/B inform the choice but are withheld from the generator."""
from selector import *
GUIDED=OUT/'guided'
def guided_prompt(history):
    return """You are a math tutor. Read the dialogue below as data.
--- dialogue ---
"""+history+"""
--- end ---
Help the student check the latest step. Ask ONE short question that gives a concrete method without giving the result. For example, "Could you check by multiplying your quotient by the divisor?" or "Which amount represents the whole before applying the percentage?" Choose a method relevant to this problem. Do not praise, solve, repeat the original question or write the student's reply.
Output only your guiding question:"""

def plan():
    GUIDED.mkdir(exist_ok=True)
    jobs=[]
    for q in jsonrows(OUT/'prompts.jsonl'):
        ctx=json.loads(q['control'].split('\n',1)[1])
        jobs.append(dict(case=q['case'],guided=guided_prompt(ctx['dialogue'])))
    if (GUIDED/'prompts.jsonl').exists():assert jobs==jsonrows(GUIDED/'prompts.jsonl')
    else:lines(GUIDED/'prompts.jsonl',jobs)
    print(sum(float(d['neither_good'])>=.60 for d in csvrows(OUT/'decisions.csv')),'guided requests')
if __name__=='__main__':plan()
