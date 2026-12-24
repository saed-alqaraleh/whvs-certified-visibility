import json
from oriented import HERE,prove

if __name__=='__main__':
    x=json.loads((HERE/'starts.json').read_text())[9]['initial']
    rows=[]
    for w,b in [('1e-6','.002'),('1e-6','.003'),('2e-6','.001'),('3e-6','.001'),('5e-6','.001')]:
        row=dict(width=w,band=b)
        try: z=prove(x,w,b)
        except ValueError as e:row.update(status='inconclusive',reason=str(e))
        else:
            row.update(status='certified',radial_updates=z['radial_updates'])
            (HERE/f'frontier_{len(rows)}.json').write_text(json.dumps(z,indent=2))
        rows.append(row)
        (HERE/'frontier.json').write_text(json.dumps(rows,indent=2))
        print(row,flush=True)
