"""Generate experiment figures using only CSV outputs from actual runs."""
import csv
import statistics
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent / 'results'

def load(name):
    with open(ROOT/name) as file:
        return list(csv.DictReader(file))

def save(name):
    plt.tight_layout()
    plt.savefig(ROOT/name,dpi=150)
    plt.close()

def main():
    rows=load('search.csv')
    levels=['easy','medium','hard']
    for method in ('ucs','manhattan','terrain'):
        plt.plot(levels,[statistics.mean(int(r['expanded']) for r in rows if r['difficulty']==d and r['method']==method) for d in levels],marker='o',label=method)
    plt.ylabel('Mean nodes expanded'); plt.legend(); plt.title('Search across 20 maps per difficulty'); save('search.png')
    rows=load('csp.csv')
    methods=['plain','mrv','forward','ac3']
    plt.bar(methods,[sum(int(r['backtracks']) for r in rows if r['method']==m) for m in methods]); plt.ylabel('Total backtracks'); save('csp_backtracks.png')
    plt.bar(methods,[statistics.mean(float(r['seconds']) for r in rows if r['method']==m)*1000 for m in methods]); plt.ylabel('Mean runtime (ms)'); save('csp_runtime.png')
    rows=load('games.csv')
    plt.bar(['Minimax','Unordered AB','Ordered AB'],[statistics.mean(int(r['plain_nodes']) for r in rows),statistics.mean(int(r['pruned_nodes']) for r in rows if r['ordered']=='False'),statistics.mean(int(r['pruned_nodes']) for r in rows if r['ordered']=='True')]); plt.ylabel('Mean nodes visited'); save('game_nodes.png')
    rows=load('value_iteration.csv'); plt.plot([int(r['sweep']) for r in rows],[float(r['max_change']) for r in rows],marker='o'); plt.xlabel('Sweep'); plt.ylabel('Max value change'); save('value_iteration.png')
    rows=load('policy_iteration.csv'); plt.plot([int(r['iteration']) for r in rows],[int(r['changed_actions']) for r in rows],marker='o'); plt.xlabel('Iteration'); plt.ylabel('Changed policy actions'); save('policy_iteration.png')
    rows=load('policy.csv'); from ast import literal_eval
    codes={'advance':0,'rest':1,'retreat':2,'drink_potion':3,'scan':4}
    # Slice: first floor, potion available, no relic, mana available.
    matrix=[[0]*4 for _ in range(2)]
    for r in rows:
        f,h,s,p,relic,t,m=literal_eval(r['state'])
        if (f,p,relic,m)==(1,1,0,1):
            matrix[h][s*2+t]=codes[r['action']]
    plt.imshow(matrix,vmin=0,vmax=4,aspect='auto'); plt.yticks([0,1],['low health','high health']); plt.xticks(range(4),['low S/low T','low S/high T','high S/low T','high S/high T'],rotation=15)
    for i in range(2):
        for j in range(4):
            plt.text(j,i,list(codes)[matrix[i][j]],ha='center',color='white')
    plt.title('Policy slice (S=stamina, T=threat)'); save('policy_slice.png')
    rows=load('rl_curves.csv')
    for strategy in ('decay','optimistic'):
        selected=[r for r in rows if r['strategy']==strategy]
        x=[int(r['episode']) for r in selected]
        line,=plt.plot(x,[float(r['mean']) for r in selected],label=strategy)
        plt.fill_between(x,[float(r['low']) for r in selected],[float(r['high']) for r in selected],alpha=.15,color=line.get_color())
    plt.axhline(float(rows[0]['offline_optimum']),linestyle='--',label='Offline optimum'); plt.xlabel('Training episode'); plt.ylabel('Mean discounted return'); plt.legend(); save('learning_curves.png')
    rows=load('vpi.csv'); x=[float(r['cost']) for r in rows]; plt.plot(x,[float(r['net_value']) for r in rows],label='Observe first'); plt.plot(x,[float(r['act_value']) for r in rows],label='Act now'); plt.xlabel('Mana cost (utility units)'); plt.ylabel('Expected utility'); plt.legend(); save('vpi.png')
    print('Figures saved to results/')

if __name__=='__main__':
    main()
