import json
from guard import HERE, prove

if __name__=='__main__':
    s=json.loads((HERE/'starts.json').read_text())[9]['initial']
    configs=[('1e-7','.001',27,1),('1e-7','.0001',27,3),('1e-7','.0001',26,3),
             ('1.25e-7','1e-5',26,3),('1.5e-7','1e-6',26,3),('1.25e-7','1e-6',26,27)]
    rows=[]
    for i,(w,b,n,k) in enumerate(configs):
        row=dict(width=w,band=b,steps=n,free_steps=min(n,k))
        try:
            result=prove(s,w,b,n,min(n,k))
        except (ValueError,AssertionError) as err:
            row.update(status='inconclusive',reason=str(err))
        else:
            row.update(status='certified')
            (HERE/f'refined_{i}.json').write_text(json.dumps(result,indent=2))
        rows.append(row)
        print(row,flush=True)
        (HERE/'refinement.json').write_text(json.dumps(rows,indent=2))
