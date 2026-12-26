import mujoco
import mujoco.viewer
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random

# -------------------------------------------------------------
# 1. 생존 회피 신경망 (Policy & Survival Network)
# -------------------------------------------------------------
class SurvivalController(nn.Module):
    def __init__(self):
        super(SurvivalController, self).__init__()
        # 입력 6개: [로봇 qpos(2), qvel(2), 물체 상대 x위치(1), 물체 x속도(1)]
        # 출력 2개: 로봇 관절 회피 토크 (motor1, motor2)
        self.net = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)

# 모델, 최적화 알고리즘(Adam) 생성
controller = SurvivalController()
optimizer = optim.Adam(controller.parameters(), lr=0.01)

# MuJoCo 로드
model = mujoco.MjModel.from_xml_path("model.xml")
data = mujoco.MjData(model)

# -------------------------------------------------------------
# 2. 4가지 환경 스폰 함수 (빠름/느림 x 단단함/말랑함)
# -------------------------------------------------------------
def spawn_random_obstacle(data, model):
    # 물체 초기 위치 리셋 (x=2.0m 지점, z=0.7m~1.3m)
    data.qpos[2] = 2.0  # obstacle x
    data.qpos[3] = 0.0  # obstacle y
    data.qpos[4] = random.uniform(0.7, 1.3) # obstacle z

    # 4가지 랜덤 상태 조합
    is_fast = random.choice([True, False])
    is_hard = random.choice([True, False])

    # 속도 설정 (빠름: -4.0 m/s, 느림: -1.0 m/s 로봇 쪽으로 발사)
    speed = -4.0 if is_fast else -1.0
    data.qvel[2] = speed
    data.qvel[3] = 0.0
    data.qvel[4] = 0.0

    # 물성(단단함/탄성) 설정: geom_solref (탄성계수)
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_geom")
    if is_hard:
        model.geom_solref[geom_id] = np.array([0.001, 1.0])  # 단단함 (반발력 큼)
    else:
        model.geom_solref[geom_id] = np.array([0.08, 1.0])   # 말랑함 (충격 흡수)

    hardness_factor = 2.0 if is_hard else 0.2
    return abs(speed), hardness_factor

# -------------------------------------------------------------
# 3. 메인 시뮬레이션 & 자율 학습 루프
# -------------------------------------------------------------
with mujoco.viewer.launch_passive(model, data) as viewer:
    speed_val, hardness_val = spawn_random_obstacle(data, model)
    episode_pain = []

    while viewer.is_running():
        step_start = time.time()

        # ---------------------------------------------------------
        # [Step 1] 관찰 데이터 구성 (State Observation)
        # ---------------------------------------------------------
        tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
        tip_pos = data.site_xpos[tip_id]  # 손끝 3D 위치
        obs_pos = data.qpos[2:5]           # 물체 3D 위치
        
        rel_x = obs_pos[0] - tip_pos[0]    # 물체와 손끝 사이 x 거리
        obs_vx = data.qvel[2]              # 물체 x 속도

        # 입력 텐서 생성 (로봇 상태 4개 + 물체 정보 2개 = 총 6개)
        state_np = np.concatenate([data.qpos[:2], data.qvel[:2], [rel_x, obs_vx]])
        state_tensor = torch.from_numpy(state_np).float()

        # ---------------------------------------------------------
        # [Step 2] 신경망 추론 (Forward Pass)
        # ---------------------------------------------------------
        action_tensor = controller(state_tensor)
        
        # 모터 제어 인가
        data.ctrl[0] = action_tensor[0].item() * 3.0
        data.ctrl[1] = action_tensor[1].item() * 3.0

        # 시뮬레이션 스텝 전진
        mujoco.mj_step(model, data)

        # ---------------------------------------------------------
        # [Step 3] 본능적 통증(Pain) 감지
        # ---------------------------------------------------------
        # 충돌 시 발생하는 반발력(Contact Force) 측정
        contact_force = 0.0
        for i in range(data.ncon):
            contact = data.contact[i]
            c_array = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, c_array)
            contact_force += np.linalg.norm(c_array[:3])

        # 유전자 본능 메커니즘: Pain = 충돌 힘 * 물체 단단함 * 물체 속도
        pain = contact_force * hardness_val * (speed_val ** 2)
        episode_pain.append(pain)

        # ---------------------------------------------------------
        # [Step 4] 물체가 로봇을 지나치거나 충돌 후 에피소드 종료/학습
        # ---------------------------------------------------------
        if obs_pos[0] < -0.5:  # 물체가 뒤로 완전히 넘어간 경우
            # 에피소드 동안 누적된 아픔(Pain)의 합을 Loss(손실)로 설정
            total_pain = torch.tensor(sum(episode_pain), requires_grad=True)
            
            # 본능적 학습: Pain(Loss)을 최소화하도록 신경망 역전파(Backpropagation)
            optimizer.zero_grad()
            total_pain.backward()
            optimizer.step()

            print(f"[학습 완료] 물체 속도: {speed_val:.1f} | 단단함: {hardness_val:.1f} -> 감지된 총 Pain: {total_pain.item():.2f}")

            # 다음 물체 발사 리셋
            mujoco.mj_resetData(model, data)
            speed_val, hardness_val = spawn_random_obstacle(data, model)
            episode_pain = []

        viewer.sync()

        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)