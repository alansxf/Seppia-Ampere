import smoke,json,re
with smoke.request('models') as f:model=json.load(f)['data'][0]['id']
def run(label,prompt,expected,limit=128):
 r=smoke.measure(model,prompt,limit)
 out=r['text'].strip()
 pairs=re.findall(r'(\d+)[,，]\s*(?:数量)?(\d+)',out)
 exact=out==expected
 values=exact if label.startswith('sum') else pairs[-3:]==re.findall(r'(\d+),(\d+)',expected)
 print(json.dumps(dict(case=label,exact=exact,expected=expected,values=values,**r),ensure_ascii=False),flush=True)
for x,y in [(17,26),(59,78),(412,689),(1453,882),(3456,789)]:
 run('sum'+str(x),'只输出计算结果的阿拉伯数字：%d+%d等于多少？'%(x,y),str(x+y),48)
for j,ids in enumerate([(17,133,248),(17,133,248),(17,133,248),(3,249,520),(19,266,492),(44,301,501),(129,288,511),(5,166,402),(37,298,522),(22,309,490)]):
 k=max(j-2,0)
 def pair(i):return ((i*17+k)%47,i*7+k)
 records=''.join(f'第{i}号：仓库{pair(i)[0]}，数量{pair(i)[1]}件，已核对。\n' for i in range(1,529))
 prompt=records+'请查找第'+'、'.join(map(str,ids))+'号记录，依次输出每条记录中“仓库”后面的数字和“数量”后面的数字。不要输出记录序号。每行格式：仓库号,件数。'
 run('lookup'+str(j),prompt,'\n'.join('%d,%d'%pair(i) for i in ids))
