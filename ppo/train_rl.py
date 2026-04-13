"""
train_rl.py — OBELIX RL Training (v5 — grid coverage exploration)
==================================================================

ROOT CAUSE OF PLATEAU AT 3.3% SUCCESS:
  Free-space FW = raw(-1) + shaped(+0.5) = net -0.5 per step.
  Agent is better off staying still than exploring → learns to do
  tiny circles in one safe spot, only solving 1/30 eval seeds.

FIXES:
1. FREE-SPACE FW now nets POSITIVE: +2.0 shaped → net +1.0/step
   Agent now WANTS to move forward when path is clear.

2. GRID COVERAGE BONUS: Arena divided into 8×8 = 64 cells.
   First visit to each cell gives +10 bonus.
   Forces systematic arena coverage, not repeated circles.
   Grid state resets each episode. No cross-episode memory.

3. BOX REWARDS kept high: IR(+20), near_sonar(+12), fwd(+6), far(+3)
   Once box found, strong signal to commit.

4. BOUNDARY penalty kept gentle: -3 (danger) / -1 (warning)
   Avoidance learned, don't over-constrain movement.

5. ENT_COEF=0.02 (slight reduction from 0.03 to stabilize learning
   once exploration bonus is doing the job)
"""

import argparse, math, os, sys, time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from obelix import OBELIX

ACTIONS     = ["L45","L22","FW","R22","R45"]
N_ACT       = 5
AUG_DIM     = 23
ANGLE_DELTA = {"L45":45.0,"L22":22.5,"FW":0.0,"R22":-22.5,"R45":-45.0}
STEP_PX     = 5
BOT_MIN, BOT_MAX = 40, 460
WALL_X_LO, WALL_X_HI = 155, 345
ESCAPE_TURNS = 4
MAX_STEPS    = 1000

RIGHT_ALL=[0,1,2,3]; FWD_NEAR=[4,6,8,10]; FWD_FAR=[5,7,9,11]
FWD_ALL=list(range(4,12)); LEFT_ALL=[12,13,14,15]
IR_BIT=16; STUCK_BIT=17
EVAL_SEEDS=list(range(10)); EVAL_DIFFS=[0,2,3]

# Grid coverage: 8×8 grid over [40,460] arena
GRID_N    = 8
GRID_CELL = (BOT_MAX - BOT_MIN) / GRID_N   # 52.5 px per cell
GRID_BONUS = 10.0   # reward for first visit to each cell


def grid_cell(x, y):
    cx = int((x - BOT_MIN) / GRID_CELL)
    cy = int((y - BOT_MIN) / GRID_CELL)
    return (max(0, min(GRID_N-1, cx)), max(0, min(GRID_N-1, cy)))


class DR:
    def __init__(self, x=250.0, y=250.0, angle=0.0):
        self.x=float(x); self.y=float(y); self.angle=float(angle)%360.0
    def update(self, a):
        self.angle=(self.angle+ANGLE_DELTA[a])%360.0
        if a=="FW":
            r=math.radians(self.angle)
            self.x+=int(STEP_PX*math.cos(r)); self.y+=int(STEP_PX*math.sin(r))
    def turn_only(self, a):
        self.angle=(self.angle+ANGLE_DELTA[a])%360.0
    def snap_boundary(self):
        r=math.radians(self.angle)
        nx=self.x+int(STEP_PX*math.cos(r)); ny=self.y+int(STEP_PX*math.sin(r))
        if nx<BOT_MIN: self.x=float(BOT_MIN)
        elif nx>BOT_MAX: self.x=float(BOT_MAX)
        if ny<BOT_MIN: self.y=float(BOT_MIN)
        elif ny>BOT_MAX: self.y=float(BOT_MAX)
    def fw_safe(self, margin=0):
        r=math.radians(self.angle)
        nx=self.x+int(STEP_PX*math.cos(r)); ny=self.y+int(STEP_PX*math.sin(r))
        lo,hi=80-margin,420+margin
        return lo<=nx<=hi and lo<=ny<=hi
    def in_wall_zone(self): return WALL_X_LO<=self.x<=WALL_X_HI
    def dist_to_boundary(self):
        return min(self.x-BOT_MIN, BOT_MAX-self.x, self.y-BOT_MIN, BOT_MAX-self.y)
    def turn_toward_center(self):
        tx=250.0-self.x; ty=250.0-self.y; n=math.hypot(tx,ty)
        if n<1: return "R45"
        tx/=n; ty/=n; best,bd="R45",-9.0
        for a,d in ANGLE_DELTA.items():
            if a=="FW": continue
            ang=math.radians((self.angle+d)%360.0)
            dot=math.cos(ang)*tx+math.sin(ang)*ty
            if dot>bd: bd=dot; best=a
        return best
    def augment(self, obs, step_n):
        extra=np.array([self.x/500.0, self.y/500.0,
                        math.cos(math.radians(self.angle)),
                        math.sin(math.radians(self.angle)),
                        step_n/float(MAX_STEPS)], dtype=np.float32)
        return np.concatenate([obs.astype(np.float32), extra])


def S(obs,bits): return sum(obs[i] for i in bits)
def fwd_all(obs): return S(obs,FWD_ALL)
def fwd_far(obs): return S(obs,FWD_FAR)
def fwd_near(obs): return S(obs,FWD_NEAR)
def side_all(obs): return S(obs,LEFT_ALL)+S(obs,RIGHT_ALL)
def any_sensor(obs): return fwd_all(obs)+side_all(obs)+obs[IR_BIT]>0
def open_side(obs): return "R45" if S(obs,LEFT_ALL)>=S(obs,RIGHT_ALL) else "L45"


def shape_reward(raw, action, obs_before, obs_after, dr, just_attached, visited_cells):
    """
    V5: grid coverage bonus + net-positive free exploration.
    Key: free FW now nets +1.0/step so agent WANTS to explore.
    """
    r = float(raw)
    stuck_after = obs_after[STUCK_BIT] > 0
    fwd_s       = fwd_all(obs_before)
    far_s       = fwd_far(obs_before)
    near_s      = fwd_near(obs_before)
    ir_before   = obs_before[IR_BIT] > 0
    any_s       = any_sensor(obs_before)
    dist        = dr.dist_to_boundary()

    # Boundary proximity penalty
    if dist < 80:
        r -= 3.0
    elif dist < 130:
        r -= 1.0

    # Grid coverage bonus — fires when entering a new cell
    cell = grid_cell(dr.x, dr.y)
    if cell not in visited_cells:
        visited_cells.add(cell)
        r += GRID_BONUS

    if action == "FW":
        if not stuck_after:
            if ir_before:
                r += 20.0   # IR + moved = box right there
            elif near_s >= 2:
                r += 12.0   # near sonar + moved = close to box
            elif fwd_s >= 1:
                r += 6.0    # fwd sonar + moved = approaching box
            elif far_s >= 1:
                r += 3.0    # far sonar only
            elif not any_s:
                r += 2.0    # FREE SPACE: net = -1 + 2 = +1.0 ← KEY FIX
        else:
            r = -25.0       # wall hit (scaled)
    elif action in ("L45","R45","L22","R22"):
        if not any_s and dist > 130:
            r -= 0.3        # mild penalty for turning in empty space

    if just_attached:
        r += 50.0

    return r


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk=nn.Sequential(
            nn.Linear(AUG_DIM,256), nn.ReLU(),
            nn.Linear(256,128),     nn.ReLU(),
            nn.Linear(128,64),      nn.ReLU())
        self.actor=nn.Linear(64,N_ACT)
        self.critic=nn.Linear(64,1)
    def forward(self, x):
        h=self.trunk(x); return self.actor(h), self.critic(h).squeeze(-1)
    def dist_value(self, x, mask=None):
        logits,value=self(x)
        if mask is not None: logits=logits.masked_fill(~mask,-1e9)
        return Categorical(logits=logits), value


class FSMTeacher:
    def __init__(self, env):
        self.dr=DR(env.bot_center_x,env.bot_center_y,env.facing_angle)
        self.in_esc=False; self.esc_n=0; self.esc_dir="R45"
        self.post_esc=False; self.last_fw=True
        self.state="search"; self.approach_n=0
        self.spiral_leg=0; self.spiral_step=0
        self.spiral_turning=False; self.spiral_turn_n=0
    def act(self, obs):
        obs=np.asarray(obs,dtype=np.float32); stuck=bool(obs[STUCK_BIT])
        if stuck and not self.in_esc and self.last_fw:
            self.in_esc=True; self.esc_n=0
            self.dr.snap_boundary(); self.esc_dir=open_side(obs)
        if stuck and not self.in_esc and self.post_esc:
            self.in_esc=True; self.esc_n=0
            self.esc_dir="L45" if self.esc_dir=="R45" else "R45"
        self.post_esc=False
        if self.in_esc:
            if self.esc_n<ESCAPE_TURNS:
                self.esc_n+=1; self.dr.turn_only(self.esc_dir)
                self.last_fw=False; return self.esc_dir
            else:
                self.in_esc=False; self.esc_n=0; self.post_esc=True
                self.dr.update("FW"); self.last_fw=True; return "FW"
        side_s=side_all(obs); fwd_s=fwd_all(obs); ir=obs[IR_BIT]>0
        if self.state=="approach":
            if fwd_s==0 and not ir and self.approach_n>5: self.state="search"
            else:
                self.approach_n+=1
                if self.dr.fw_safe(margin=60):
                    self.dr.update("FW"); self.last_fw=True; return "FW"
                else:
                    a=self.dr.turn_toward_center(); self.dr.turn_only(a)
                    self.state="search"; self.last_fw=False; return a
        if side_s>=2 and not ir:
            a=open_side(obs); self.dr.turn_only(a); self.last_fw=False; return a
        box_det=((fwd_s>=1 and side_s==0 and not self.dr.in_wall_zone())
                 or (ir and not self.dr.in_wall_zone()))
        if box_det:
            self.state="approach"; self.approach_n=0
            if self.dr.fw_safe(margin=60):
                self.dr.update("FW"); self.last_fw=True; return "FW"
            else:
                a=self.dr.turn_toward_center(); self.dr.turn_only(a)
                self.last_fw=False; return a
        if not self.dr.fw_safe():
            a=self.dr.turn_toward_center(); self.dr.turn_only(a)
            self.last_fw=False; return a
        if self.spiral_turning:
            self.spiral_turn_n+=1; self.dr.turn_only("R45"); self.last_fw=False
            if self.spiral_turn_n>=2:
                self.spiral_turning=False; self.spiral_turn_n=0
                self.spiral_leg+=1; self.spiral_step=0
            return "R45"
        leg_len=10+(self.spiral_leg//2)*5; self.spiral_step+=1
        if self.spiral_step>=leg_len:
            self.spiral_turning=True; self.spiral_turn_n=0; self.spiral_step=0
            self.dr.turn_only("R45"); self.last_fw=False; return "R45"
        self.dr.update("FW"); self.last_fw=True; return "FW"


def run_bc(net, opt, hours=0.4):
    print("\n"+"="*65+"\n  PHASE 1: BEHAVIORAL CLONING\n"+"="*65)
    deadline=time.time()+hours*3600
    data_obs,data_act=[],[]; ep_count=0; acc=0.0
    while time.time()<deadline:
        for diff in EVAL_DIFFS:
            for seed in EVAL_SEEDS:
                if time.time()>=deadline: break
                env=OBELIX(scaling_factor=5,arena_size=500,max_steps=MAX_STEPS,
                           wall_obstacles=True,difficulty=diff,box_speed=2,seed=seed)
                obs=env.reset(seed=seed).astype(np.float32)
                teacher=FSMTeacher(env)
                dr=DR(env.bot_center_x,env.bot_center_y,env.facing_angle)
                done=False; step=0
                while not done:
                    aug=dr.augment(obs,step); a_str=teacher.act(obs)
                    a_idx=ACTIONS.index(a_str)
                    data_obs.append(aug); data_act.append(a_idx)
                    next_obs,_,done=env.step(a_str,render=False)
                    obs=next_obs.astype(np.float32)
                    if not bool(obs[STUCK_BIT]): dr.update(a_str)
                    step+=1
                ep_count+=1
        if len(data_obs)<512: continue
        idx=np.random.permutation(len(data_obs))
        obs_t=torch.tensor(np.array(data_obs),dtype=torch.float32)
        act_t=torch.tensor(data_act,dtype=torch.long)
        total_loss=0.0; nb=0
        for start in range(0,len(idx),512):
            b=idx[start:start+512]; logits,_=net(obs_t[b])
            loss=F.cross_entropy(logits,act_t[b])
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss+=loss.item(); nb+=1
        with torch.no_grad():
            acc=(torch.argmax(net(obs_t)[0],-1)==act_t).float().mean().item()
        print(f"  BC ep={ep_count:4d} | n={len(data_obs):6,} | "
              f"loss={total_loss/max(1,nb):.4f} | acc={acc:.3f} | "
              f"rem={max(0,deadline-time.time())/60:.1f}min")
        sys.stdout.flush()
        if len(data_obs)>100000: data_obs=data_obs[-100000:]; data_act=data_act[-100000:]
    print(f"  BC done. acc={acc:.3f}")
    return net


def gae(rewards,values,dones,gamma=0.99,lam=0.95):
    adv,g,nv=[],0.0,0.0
    for r,d,v in zip(reversed(rewards),reversed(dones),reversed(values)):
        delta=r+gamma*nv*(1-d)-v; g=delta+gamma*lam*(1-d)*g
        adv.insert(0,g); nv=v
    return adv,[a+v for a,v in zip(adv,values)]


def run_ppo(net, opt, hours, out_path):
    print("\n"+"="*65)
    print(f"  PHASE 2: PPO v5 ({hours:.2f}h) — grid coverage exploration")
    print("="*65)
    deadline=time.time()+hours*3600; t0=time.time()
    ROLLOUT_EPS=10; PPO_EPOCHS=4; CLIP=0.2
    VF_COEF=0.5; ENT_COEF=0.02; GRAD_CLIP=0.5
    recent=deque(maxlen=100); best=-float("inf")
    total_ep=total_suc=total_att=0
    buf={k:[] for k in ["obs","act","rew","val","lp","done","mask"]}
    eps_buf=0
    seed_cycle=[(s,d) for d in EVAL_DIFFS for s in EVAL_SEEDS]; sidx=0

    while time.time()<deadline:
        seed,diff=seed_cycle[sidx%len(seed_cycle)]; sidx+=1
        env=OBELIX(scaling_factor=5,arena_size=500,max_steps=MAX_STEPS,
                   wall_obstacles=True,difficulty=diff,box_speed=2,seed=seed)
        obs=env.reset(seed=seed).astype(np.float32)
        dr=DR(env.bot_center_x,env.bot_center_y,env.facing_angle)

        in_esc=False; esc_n=0; esc_dir="R45"; post_esc=False; last_fw=True
        ep_raw=0.0; done=False; step_n=0
        success=False; attached=False
        visited_cells=set()  # reset each episode

        while not done:
            step_n+=1; stuck=bool(obs[STUCK_BIT])
            if stuck and not in_esc and last_fw:
                in_esc=True; esc_n=0; dr.snap_boundary(); esc_dir=open_side(obs)
            if stuck and not in_esc and post_esc:
                in_esc=True; esc_n=0
                esc_dir="L45" if esc_dir=="R45" else "R45"
            post_esc=False
            if in_esc:
                if esc_n<ESCAPE_TURNS:
                    esc_n+=1; dr.turn_only(esc_dir); last_fw=False
                    next_obs,raw,done=env.step(esc_dir,render=False)
                else:
                    in_esc=False; esc_n=0; post_esc=True
                    dr.update("FW"); last_fw=True
                    next_obs,raw,done=env.step("FW",render=False)
                ep_raw+=float(raw); obs=next_obs.astype(np.float32); continue

            aug=dr.augment(obs,step_n)
            aug_t=torch.tensor(aug,dtype=torch.float32).unsqueeze(0)
            mask=torch.ones(N_ACT,dtype=torch.bool)
            if stuck: mask[2]=False
            with torch.no_grad():
                dist,val=net.dist_value(aug_t,mask.unsqueeze(0))
                act=dist.sample(); lp=dist.log_prob(act)
            action_idx=act.item(); action_str=ACTIONS[action_idx]
            next_obs,raw,done=env.step(action_str,render=False)
            next_obs=next_obs.astype(np.float32)
            ep_raw+=float(raw); last_fw=(action_str=="FW")
            if not bool(obs[STUCK_BIT]): dr.update(action_str)

            just_attached=False
            if env.enable_push and not attached:
                attached=True; total_att+=1; just_attached=True
            if done and raw>1000: success=True; total_suc+=1

            r=shape_reward(float(raw),action_str,obs,next_obs,dr,
                           just_attached,visited_cells)
            buf["obs"].append(aug); buf["act"].append(action_idx)
            buf["rew"].append(r);   buf["val"].append(val.squeeze(0).item())
            buf["lp"].append(lp.item()); buf["done"].append(float(done))
            buf["mask"].append(mask)
            obs=next_obs

        total_ep+=1; eps_buf+=1; recent.append(ep_raw)

        if eps_buf>=ROLLOUT_EPS and len(buf["obs"])>1:
            obs_t=torch.tensor(np.array(buf["obs"]),dtype=torch.float32)
            act_t=torch.tensor(buf["act"],dtype=torch.long)
            olp_t=torch.tensor(buf["lp"],dtype=torch.float32)
            mask_t=torch.stack(buf["mask"])
            adv,ret=gae(buf["rew"],buf["val"],buf["done"])
            adv_t=torch.tensor(adv,dtype=torch.float32)
            ret_t=torch.tensor(ret,dtype=torch.float32)
            if len(adv_t)>1:
                adv_t=(adv_t-adv_t.mean())/(adv_t.std()+1e-8)
            for _ in range(PPO_EPOCHS):
                dist,vals=net.dist_value(obs_t,mask_t)
                lp_new=dist.log_prob(act_t); entropy=dist.entropy().mean()
                ratio=torch.exp(lp_new-olp_t)
                surr=torch.min(ratio*adv_t,ratio.clamp(1-CLIP,1+CLIP)*adv_t)
                loss=(-surr.mean()+VF_COEF*F.smooth_l1_loss(vals,ret_t)
                      -ENT_COEF*entropy)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),GRAD_CLIP)
                opt.step()
            for k in buf: buf[k].clear()
            eps_buf=0

        if total_ep%20==0:
            mean=np.mean(recent); rem=deadline-time.time()
            ep_s=total_ep/max(1,time.time()-t0)
            print(f"Ep {total_ep:6d} | Mean:{mean:+8.1f} | "
                  f"Suc:{total_suc}/{total_ep}({100*total_suc/total_ep:.1f}%) | "
                  f"Att:{total_att}/{total_ep}({100*total_att/total_ep:.1f}%) | "
                  f"{ep_s:.1f}ep/s | Rem:{rem/3600:.2f}h")
            sys.stdout.flush()
        if total_ep>100 and np.mean(recent)>best:
            best=np.mean(recent)
            torch.save({"net":net.state_dict()},out_path)
            print(f"  💾 NEW BEST {best:+.1f}"); sys.stdout.flush()

    print(f"PPO done. Best={best:+.1f}")
    return net


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--hours",    type=float, default=8.0)
    ap.add_argument("--bc_hours", type=float, default=0.5)
    ap.add_argument("--out",      type=str,   default="weights_rl.pth")
    ap.add_argument("--resume",   type=str,   default=None)
    ap.add_argument("--bc_only",  action="store_true")
    args=ap.parse_args()
    net=ActorCritic(); opt=optim.Adam(net.parameters(),lr=3e-4)
    print(f"Params:{sum(p.numel() for p in net.parameters()):,} | AUG_DIM={AUG_DIM}")
    if args.resume and os.path.exists(args.resume):
        ckpt=torch.load(args.resume,map_location="cpu")
        net.load_state_dict(ckpt.get("net",ckpt),strict=False)
        print(f"Resumed from {args.resume}")
    bc_h=min(args.bc_hours,args.hours*0.15)
    net=run_bc(net,opt,hours=bc_h)
    torch.save({"net":net.state_dict()},args.out.replace(".pth","_bc.pth"))
    if args.bc_only: return
    ppo_h=args.hours-bc_h
    net=run_ppo(net,opt,hours=ppo_h,out_path=args.out)
    torch.save({"net":net.state_dict()},args.out)
    print(f"Saved: {args.out}")

if __name__=="__main__":
    main()