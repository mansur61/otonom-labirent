import heapq
import time
import statistics
import copy
import numpy as np

def search(env, heuristic=False):
    start, goal = env.start, env.goal
    h = lambda p: sum(abs(a-b) for a,b in zip(p,goal)) if heuristic else 0
    queue=[(h(start),h(start),0,start)]; costs={start:0}; count=0
    while queue:
        _,_,g,p=heapq.heappop(queue)
        if g!=costs[p]: continue
        count+=1
        if p==goal: return g,count
        for dr,dc in env.actions.values():
            n=(p[0]+dr,p[1]+dc)
            if env.is_valid(n) and g+1<costs.get(n,float('inf')):
                costs[n]=g+1; heapq.heappush(queue,(g+1+h(n),h(n),g+1,n))
    return None,count

def evaluate_policy(env, learner, limit=200):
    env.reset(); collisions=0
    for step in range(1,limit+1):
        a=int(np.argmax(learner.q[env.position]))
        collisions+=int(not env.move(learner.actions[a]))
        if env.is_goal(): return True,step,collisions
    return False,limit,collisions

def run_benchmark(env, learner_class, episodes=1000, seeds=range(10)):
    rows=[]; adaptation=[]
    changed=copy.deepcopy(env); changed.maze[2][3]=1
    for label,world in [('Orijinal',env),('Yeni engel',changed)]:
        for name,heuristic in [('Dijkstra',False),('A*',True)]:
            times=[]
            for _ in range(100):
                t=time.perf_counter(); cost,count=search(world,heuristic); times.append((time.perf_counter()-t)*1000)
            rows.append(dict(Ortam=label,Algoritma=name,Adim=cost,Dugum=count,Medyan_ms=statistics.median(times)))
    for seed in seeds:
        world=copy.deepcopy(env); learner=learner_class(world,seed=seed)
        t=time.perf_counter(); learner.train(episodes=episodes); training=time.perf_counter()-t
        for label,test in [('Orijinal',world),('Yeni engel',copy.deepcopy(changed))]:
            t=time.perf_counter(); success,steps,collisions=evaluate_policy(test,learner); elapsed=(time.perf_counter()-t)*1000
            adaptation.append(dict(Ortam=label,Seed=seed,Basari=int(success),Adim=steps,Engel=collisions,Egitim_s=training,Politika_ms=elapsed))
        learner.env=copy.deepcopy(changed); learner.train(episodes=episodes)
        success,steps,collisions=evaluate_policy(learner.env,learner)
        adaptation.append(dict(Ortam='Yeniden eğitim',Seed=seed,Basari=int(success),Adim=steps,Engel=collisions,Egitim_s=None,Politika_ms=None))
    return rows,adaptation


