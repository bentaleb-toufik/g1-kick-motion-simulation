// Unitree G1 TSID standing/transfer check: TSID every 2 ms, all 29 torques.
// Measures MuJoCo contact forces (plant), not QP-planned wrenches.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <mujoco/mujoco.h>
#ifdef RP1_HAS_GLFW_VIEWER
#include <GLFW/glfw3.h>
static bool g_button_left=false,g_button_middle=false,g_button_right=false;
static double g_lastx=0,g_lasty=0; static mjvCamera* g_cam_ptr=nullptr; static mjModel* g_model_ptr=nullptr;
static void mouse_button_cb(GLFWwindow* w,int,int,int){ g_button_left=glfwGetMouseButton(w,GLFW_MOUSE_BUTTON_LEFT)==GLFW_PRESS; g_button_middle=glfwGetMouseButton(w,GLFW_MOUSE_BUTTON_MIDDLE)==GLFW_PRESS; g_button_right=glfwGetMouseButton(w,GLFW_MOUSE_BUTTON_RIGHT)==GLFW_PRESS; glfwGetCursorPos(w,&g_lastx,&g_lasty);} 
static void mouse_move_cb(GLFWwindow* w,double xpos,double ypos){ if(!g_button_left&&!g_button_middle&&!g_button_right) return; double dx=xpos-g_lastx, dy=ypos-g_lasty; g_lastx=xpos; g_lasty=ypos; int width=1,height=1; glfwGetWindowSize(w,&width,&height); bool shift=glfwGetKey(w,GLFW_KEY_LEFT_SHIFT)==GLFW_PRESS||glfwGetKey(w,GLFW_KEY_RIGHT_SHIFT)==GLFW_PRESS; mjtMouse action = g_button_right ? (shift?mjMOUSE_MOVE_H:mjMOUSE_MOVE_V) : g_button_left ? (shift?mjMOUSE_ROTATE_H:mjMOUSE_ROTATE_V) : mjMOUSE_ZOOM; if(g_model_ptr&&g_cam_ptr) mjv_moveCamera(g_model_ptr,action,dx/height,dy/height,g_cam_ptr);} 
static void scroll_cb(GLFWwindow*,double,double y){ if(g_model_ptr&&g_cam_ptr) mjv_moveCamera(g_model_ptr,mjMOUSE_ZOOM,0,-0.05*y,g_cam_ptr);} 
#endif

#include "wbc/tsid_wbc.hpp"

namespace {
using VecX = Eigen::VectorXd;
struct FootForces { double left=0; double right=0; };
struct FootWrench { Eigen::Vector3d force=Eigen::Vector3d::Zero(); Eigen::Vector3d point=Eigen::Vector3d::Zero(); int contacts=0; };

FootWrench measureFootWrench(const mjModel* m, mjData* d, bool left_side) {
  FootWrench w;
  for (int i = 0; i < d->ncon; ++i) {
    mjtNum wrench[6] = {0,0,0,0,0,0}; mj_contactForce(m, d, i, wrench);
    mjtNum f_world[3] = {0,0,0}; mju_mulMatTVec(f_world, d->contact[i].frame, wrench, 3, 3);
    for (int side = 0; side < 2; ++side) {
      const int g = side == 0 ? d->contact[i].geom1 : d->contact[i].geom2; if (g < 0) continue;
      const char* name = mj_id2name(m, mjOBJ_GEOM, g); std::string n = name ? name : "";
      if (n.empty()) { const int body = m->geom_bodyid[g]; const char* bname = mj_id2name(m, mjOBJ_BODY, body); n = bname ? bname : ""; }
      const bool match = left_side ? (n.find("left_foot")!=std::string::npos || n.find("left_ankle_roll")!=std::string::npos)
                                   : (n.find("right_foot")!=std::string::npos || n.find("right_ankle_roll")!=std::string::npos);
      if (match) { const double sign = (side==0)?1.0:-1.0; w.force += Eigen::Vector3d(sign*f_world[0],sign*f_world[1],sign*f_world[2]); w.point += Eigen::Vector3d(d->contact[i].pos[0],d->contact[i].pos[1],d->contact[i].pos[2]); ++w.contacts; }
    }
  }
  if (w.contacts > 0) w.point /= static_cast<double>(w.contacts);
  return w;
}
FootForces measureFootForces(const mjModel* m, mjData* d) {
  FootForces f; auto lw = measureFootWrench(m,d,true); auto rw = measureFootWrench(m,d,false);
  f.left = std::abs(lw.force.z()); f.right = std::abs(rw.force.z()); return f;
}

double inclination(const mjData* d) {
  const Eigen::Quaterniond q(d->qpos[3], d->qpos[4], d->qpos[5], d->qpos[6]);
  const Eigen::Vector3d up = q.normalized().toRotationMatrix().col(2);
  return std::acos(std::clamp(up.z(), -1.0, 1.0));
}
}  // namespace

int main(int argc, char** argv) {
  std::string scene = "/home/tbentaleb/rp1-whole-body-mpc/models/g1/scene_torque.xml";
  std::string mjcf  = "/home/tbentaleb/rp1-whole-body-mpc/models/g1/g1_torque.xml";
  double duration = 2.0, wbc_period = 0.002, com_shift_y = 0.0, com_shift_x = 0.0;
  bool viewer=false, move_hands=false, lift_right_foot=false, move_arms=false, bend_knees=false, kick_demo=true; // default for g1_kick_motion
  bool record=false; std::string record_dir="/tmp/g1_kick_frames";
  // positional args (keep CTest compat): scene mjcf duration wbc_period com_shift_y com_shift_x
  std::vector<std::string> pos;
  for (int i=1;i<argc;++i){ std::string a=argv[i]; if(a=="--viewer") viewer=true; else if(a=="--move-hands") move_hands=true; else if(a=="--lift-right-foot") lift_right_foot=true; else if(a=="--move-arms") move_arms=true; else if(a=="--bend-knees") bend_knees=true; else if(a=="--kick-demo") kick_demo=true; else if(a=="--record"){ record=true; viewer=true; } else if(a=="--record-dir" && i+1<argc){ record=true; viewer=true; record_dir=argv[++i]; } else pos.push_back(a); }
  if (pos.size()>0) scene=pos[0]; if (pos.size()>1) mjcf=pos[1]; if (pos.size()>2) duration=std::stod(pos[2]);
  if (pos.size()>3) wbc_period=std::stod(pos[3]); if (pos.size()>4) com_shift_y=std::stod(pos[4]); if (pos.size()>5) com_shift_x=std::stod(pos[5]);
  const bool gate_transfer = (std::abs(com_shift_x) > 1e-9 || std::abs(com_shift_y) > 1e-9);

  char error[1024] = {0};
  mjModel* m = mj_loadXML(scene.c_str(), nullptr, error, sizeof(error));
  if (!m) { std::cerr << "mj_loadXML failed: " << error << "\n"; return 1; }
  mjData* d = mj_makeData(m);
  const int stand = mj_name2id(m, mjOBJ_KEY, "stand"); if (stand >= 0) mj_resetDataKeyframe(m, d, stand); mj_forward(m, d);
  const double weight = mj_getTotalmass(m) * 9.81;

  rp1_wbc::wbc::TsIdWbcConfig cfg;
  cfg.use_mjcf = true; cfg.model_path = mjcf; cfg.base_body = "pelvis";
  cfg.sole_offset_z = -0.035; cfg.foot_back = 0.05; cfg.foot_front = 0.12; cfg.foot_half_width = 0.025; cfg.friction = 0.6;
  rp1_wbc::wbc::TsIdWbc wbc(cfg);
  std::string init_error; if (!wbc.init(&init_error)) { std::cerr << "TSID init failed: " << init_error << "\n"; return 1; }
  const int na = wbc.na();
  if (m->nq != wbc.nq() || m->nv != wbc.nv() || m->nu != na || na != 29) {
    std::cerr << "G1_MODEL_DIMENSION_MISMATCH mujoco=" << m->nq << "/" << m->nv << "/" << m->nu << " tsid=" << wbc.nq() << "/" << wbc.nv() << "/" << na << "\n"; return 1; }
  std::vector<int> actuator_for_joint(na, -1);
  for (int a = 0; a < m->nu; ++a) { const int joint = m->actuator_trnid[2 * a]; for (int i = 0; i < na; ++i) if (joint == m->njnt - na + i) actuator_for_joint[i] = a; }
  for (int i = 0; i < na; ++i) if (actuator_for_joint[i] < 0) actuator_for_joint[i] = i;

  wbc.mapState(d->qpos, d->qvel);
  const VecX q0 = wbc.q().tail(na);
  const Eigen::Vector3d com0 = wbc.com();
  const double base_z0 = d->qpos[2];
  wbc.setPostureReference(q0); wbc.setComReference(com0);

  // Optional hand tasks (G1 frames). Keep conservative.
  Eigen::Vector3d left_hand0, right_hand0; Eigen::Matrix3d left_hand_R, right_hand_R;
  bool hands_ready=false;
  if (move_hands) {
    try {
      // Use wrist yaw link frames as hand targets.
      left_hand0 = wbc.footPosition(0); right_hand0 = wbc.footPosition(1); // placeholders, overwritten below
    } catch (...) {}
  }
  // Get hand positions from model frames via MuJoCo body sites/frames by name through TSID frame task setup.
  if (move_hands) {
    auto bodyPos=[&](const char* name){ int id=mj_name2id(m,mjOBJ_BODY,name); Eigen::Vector3d p(0,0,0); if(id>=0){p=Eigen::Vector3d(d->xpos[3*id+0],d->xpos[3*id+1],d->xpos[3*id+2]);} return p; };
    auto bodyRot=[&](const char* name){ int id=mj_name2id(m,mjOBJ_BODY,name); Eigen::Matrix3d R=Eigen::Matrix3d::Identity(); if(id>=0){R=Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>>(d->xmat+9*id);} return R; };
    left_hand0 = bodyPos("left_wrist_yaw_link"); right_hand0 = bodyPos("right_wrist_yaw_link");
    left_hand_R = bodyRot("left_wrist_yaw_link"); right_hand_R = bodyRot("right_wrist_yaw_link");
    if (!lift_right_foot) {
      if (wbc.enableFrameTask("left_wrist_yaw_link", 20.0, 40.0, 8.0) && wbc.enableFrameTask("right_wrist_yaw_link", 20.0, 40.0, 8.0)) {
        wbc.setFrameReference("left_wrist_yaw_link", left_hand0, left_hand_R);
        wbc.setFrameReference("right_wrist_yaw_link", right_hand0, right_hand_R);
        hands_ready = true;
        std::cout << "HAND_TASKS enabled left=" << left_hand0.transpose() << " right=" << right_hand0.transpose() << "\n";
      } else {
        std::cout << "HAND_TASKS failed to enable\n";
      }
    } else {
      std::cout << "HAND_TASKS deferred until foot release (kick mode)\n";
    }
  }

#ifdef RP1_HAS_GLFW_VIEWER
  GLFWwindow* window=nullptr; mjvCamera cam{}; mjvOption vopt{}; mjvScene scn{}; mjrContext con{};
  std::vector<Eigen::Vector3d> traj_actual_right, traj_ref_right, traj_actual_com, traj_ref_com;
  Eigen::Vector3d last_ref_right = Eigen::Vector3d::Zero();
  Eigen::Vector3d last_ref_com = Eigen::Vector3d::Zero();
  double t = 0.0;
  if (viewer) {
    if (!glfwInit()) { std::cerr<<"GLFW init failed\n"; return 1; }
    if (record) glfwWindowHint(GLFW_VISIBLE, 0);
    window = glfwCreateWindow(1400,800,"G1 kick motion - trajectories",nullptr,nullptr);
    if(!window){glfwTerminate(); std::cerr<<"GLFW window failed\n"; return 1;}
    glfwMakeContextCurrent(window); glfwSwapInterval(1);
    mjv_defaultCamera(&cam); mjv_defaultOption(&vopt); mjv_defaultScene(&scn); mjr_defaultContext(&con);
    mjv_makeScene(m,&scn,8000); mjr_makeContext(m,&con,mjFONTSCALE_150);
    cam.distance=2.2; cam.azimuth=90; cam.elevation=-15; g_model_ptr=m; g_cam_ptr=&cam;
    glfwSetMouseButtonCallback(window,mouse_button_cb); glfwSetCursorPosCallback(window,mouse_move_cb); glfwSetScrollCallback(window,scroll_cb);
  }
  auto draw_arrow=[&](const Eigen::Vector3d& from,const Eigen::Vector3d& to,const float rgba[4],double width){ if(scn.ngeom>=scn.maxgeom) return; mjvGeom* g=scn.geoms+scn.ngeom; const mjtNum p0[3]={from.x(),from.y(),from.z()}; const mjtNum p1[3]={to.x(),to.y(),to.z()}; mjv_initGeom(g,mjGEOM_ARROW,nullptr,nullptr,nullptr,rgba); mjv_connector(g,mjGEOM_ARROW,width,p0,p1); scn.ngeom++; };
  auto draw_sphere=[&](const Eigen::Vector3d& p,double r,const float rgba[4]){ if(scn.ngeom>=scn.maxgeom) return; mjvGeom* g=scn.geoms+scn.ngeom; const mjtNum pos[3]={p.x(),p.y(),p.z()}; const mjtNum size[3]={r,0,0}; mjv_initGeom(g,mjGEOM_SPHERE,size,pos,nullptr,rgba); scn.ngeom++; };
  auto draw_line=[&](const Eigen::Vector3d& a,const Eigen::Vector3d& b,const float rgba[4],double width){ if((a-b).norm()<1e-6) return; if(scn.ngeom>=scn.maxgeom) return; mjvGeom* g=scn.geoms+scn.ngeom; const mjtNum p0[3]={a.x(),a.y(),a.z()}; const mjtNum p1[3]={b.x(),b.y(),b.z()}; mjv_initGeom(g,mjGEOM_CAPSULE,nullptr,nullptr,nullptr,rgba); mjv_connector(g,mjGEOM_CAPSULE,width,p0,p1); scn.ngeom++; };
  bool right_contact_released=false; double right_released_t=-1;
  Eigen::Vector3d right_foot_hold = Eigen::Vector3d::Zero(); Eigen::Matrix3d right_foot_rot = Eigen::Matrix3d::Identity();
  bool kick_contact_readded=false; double kick_readded_t=-1;
  int frame_id = 0;
  if (record) { std::string cmd = "mkdir -p '" + record_dir + "'"; std::system(cmd.c_str()); }
  auto render=[&](){ if(!window) return;
    if (record) {
      cam.lookat[0]=d->qpos[0]; cam.lookat[1]=d->qpos[1]; cam.lookat[2]=0.75;
      cam.azimuth = 90.0 + 50.0 * std::sin(0.25 * t);
      cam.elevation = -18.0 + 5.0 * std::sin(0.15 * t);
      cam.distance = 2.0;
    }
    mjrRect viewport={0,0,0,0}; glfwGetFramebufferSize(window,&viewport.width,&viewport.height); mjv_updateScene(m,d,&vopt,nullptr,&cam,mjCAT_ALL,&scn);
    const double scale=0.0015; // N -> m
    FootWrench lw=measureFootWrench(m,d,true), rw=measureFootWrench(m,d,false);
    const float green[4]={0.1f,0.9f,0.2f,0.9f}, redc[4]={0.9f,0.2f,0.1f,0.9f}, blue[4]={0.2f,0.4f,1.0f,0.9f}, yellow[4]={1.0f,0.9f,0.1f,0.9f};
    const float cyan[4]={0.0f,1.0f,1.0f,0.9f}, orange[4]={1.0f,0.6f,0.0f,0.9f}, magenta[4]={1.0f,0.0f,1.0f,0.8f};
    if(lw.contacts>0) draw_arrow(lw.point, lw.point - scale*lw.force, green, 0.015);
    if(rw.contacts>0) draw_arrow(rw.point, rw.point - scale*rw.force, redc, 0.015);
    Eigen::Vector3d com(d->subtree_com[0], d->subtree_com[1], d->subtree_com[2]);
    draw_sphere(com, 0.02, yellow);
    Eigen::Vector3d total = lw.force + rw.force;
    draw_arrow(Eigen::Vector3d(com.x(),com.y(),0.0), Eigen::Vector3d(com.x(),com.y(),0.0)-scale*total, blue, 0.02);
    // Actual trajectories (trail) and reference trajectories
    for (size_t i=1;i<traj_actual_right.size();++i) draw_line(traj_actual_right[i-1], traj_actual_right[i], cyan, 0.004);
    for (size_t i=1;i<traj_ref_right.size();++i)    draw_line(traj_ref_right[i-1],    traj_ref_right[i],    orange, 0.003);
    for (size_t i=1;i<traj_actual_com.size();++i)   draw_line(traj_actual_com[i-1],   traj_actual_com[i],   green, 0.003);
    for (size_t i=1;i<traj_ref_com.size();++i)      draw_line(traj_ref_com[i-1],      traj_ref_com[i],      magenta, 0.003);
    // Predicted future right-foot trajectory (from current time)
    if (kick_demo && right_contact_released) {
      auto smooth=[&](double s){ return s*s*s*(10.0 + s*(-15.0 + 6.0*s)); };
      Eigen::Vector3d prev = last_ref_right;
      for (int step=1; step<=60; ++step) {
        const double tk = (t - right_released_t) + step * 0.05;
        Eigen::Vector3d refp = right_foot_hold;
        Eigen::Vector3d chamber = right_foot_hold + Eigen::Vector3d(-0.06, -0.01, 0.15);
        Eigen::Vector3d extend  = right_foot_hold + Eigen::Vector3d(0.35, 0.00, 0.22);
        if (tk <= 2.0) { }
        else if (tk <= 4.0) { const double s=smooth(std::clamp((tk-2.0)/2.0,0.0,1.0)); refp = right_foot_hold + s*(chamber-right_foot_hold); }
        else if (tk <= 6.0) { const double s=smooth(std::clamp((tk-4.0)/2.0,0.0,1.0)); refp = chamber + s*(extend-chamber); }
        else if (tk <= 8.0) { const double s=smooth(std::clamp((tk-6.0)/2.0,0.0,1.0)); refp = extend + s*(chamber-extend); }
        else if (tk <= 10.0) { const double s=smooth(std::clamp((tk-8.0)/2.0,0.0,1.0)); refp = chamber + s*(right_foot_hold-chamber); }
        else { refp = right_foot_hold; }
        const float pred[4]={1.0f,0.3f,0.0f,0.6f};
        draw_line(prev, refp, pred, 0.0025);
        prev = refp;
      }
    }
    draw_sphere(last_ref_right, 0.012, orange);
    draw_sphere(last_ref_com, 0.012, magenta);
    mjr_render(viewport,&scn,&con);
    if (record && frame_id % 2 == 0) { // ~25 fps when sim renders every 10 steps
      std::vector<unsigned char> rgb(viewport.width * viewport.height * 3);
      mjr_readPixels(rgb.data(), nullptr, viewport, &con);
      char name[512];
      std::snprintf(name, sizeof(name), "%s/frame_%05d.ppm", record_dir.c_str(), frame_id/2);
      std::ofstream f(name, std::ios::binary);
      f << "P6\n" << viewport.width << " " << viewport.height << "\n255\n";
      for (int y = viewport.height - 1; y >= 0; --y) {
        f.write(reinterpret_cast<const char*>(rgb.data() + 3 * y * viewport.width), 3 * viewport.width);
      }
    }
    frame_id++;
    glfwSwapBuffers(window); glfwPollEvents(); };
#else
  auto render=[&](){};
#endif

  const int physics_steps = static_cast<int>(duration / m->opt.timestep);
  const int wbc_stride = std::max(1, static_cast<int>(wbc_period / m->opt.timestep));
  VecX tau = VecX::Zero(na); std::string status;
  int solves=0, solve_failures=0, nonfinite=0; double max_incl=0.0, max_tau=0.0, max_total_force=0.0, startup_max_force=0.0;
  double hold_left=0,hold_right=0,hold_com_y=0,hold_com_x=0,hold_incl_max=0; int hold_count=0;


  for (int k = 0; k < physics_steps; ++k) {
#ifdef RP1_HAS_GLFW_VIEWER
    if (viewer && window && glfwWindowShouldClose(window)) break;
#endif
    t = k * m->opt.timestep;
    if (k % wbc_stride == 0) {
      wbc.mapState(d->qpos, d->qvel);
      const double ramp = std::min(1.0, t / 1.0);
      Eigen::Vector3d com_ref = com0 + Eigen::Vector3d(com_shift_x * ramp, com_shift_y * ramp, 0.0);

      // Demo: lift right foot while balancing on left, and move hands.
      if (lift_right_foot || kick_demo) {
        const double shift_max = 0.13; // slightly more support margin for big kick
        double shift = shift_max * ramp;
        // Recovery: keep COM over support after recontact (stable). 
        // Full COM recenter is a known hard case; keep double-support balanced.
        if (kick_demo && kick_contact_readded) {
          const double sr = std::clamp((t - kick_readded_t - 3.0) / 6.0, 0.0, 1.0);
          shift = shift_max * (1.0 - 0.5 * sr); // only halfway back to avoid fall
        }
        com_ref = com0 + Eigen::Vector3d(0.0, shift, 0.0); // toward left foot
        const FootForces ff_gate = measureFootForces(m,d);
        const double total = ff_gate.left + ff_gate.right;
        const double left_frac = total>1e-6 ? ff_gate.left/total : 0.0;
        const double right_frac = total>1e-6 ? ff_gate.right/total : 0.0;
        if (!right_contact_released && (k % 500 == 0)) {
          std::cout << "TRANSFER t=" << t << " left_fz=" << ff_gate.left << " right_fz=" << ff_gate.right
                    << " left_frac=" << left_frac << " right_frac=" << right_frac << "\n";
        }
        if (!right_contact_released && t > 2.0 && left_frac > 0.80 && right_frac < 0.10) {
          right_foot_hold = wbc.footPosition(1); right_foot_rot = wbc.footRotation(1);
          wbc.releaseContact(1, 0.10); wbc.enableSwingTask(1, 150.0, 40.0, 12.0);
          wbc.setSwingReference(1, right_foot_hold, right_foot_rot);
          right_contact_released = true; right_released_t = t;
          std::cout << "RIGHT_FOOT_RELEASED t=" << t << " left_fz=" << ff_gate.left << " right_fz=" << ff_gate.right
                    << " left_frac=" << left_frac << " right_frac=" << right_frac << "\n";
        }
        if (right_contact_released) {
          const double t_kick = t - right_released_t;
          Eigen::Vector3d ref = right_foot_hold;
          auto smooth = [](double s){ return s*s*s*(10.0 + s*(-15.0 + 6.0*s)); };
          if (!kick_demo) {
            // simple stable lift
            const double p = std::clamp((t_kick - 2.0) / 5.0, 0.0, 1.0);
            const double sq = smooth(p);
            ref.z() += 0.08 * sq;
            ref.x() += 0.20 * sq;
          } else {
            // Realistic kick: chamber -> extend -> retract -> place -> recover
            // 0-1.5s stabilize
            // 1.5-3.0s chamber (flex knee): foot back and up
            // 3.0-4.5s extend kick: forward and up
            // 4.5-6.0s retract to chamber
            // 6.0-7.5s return to start position
            // 7.5+ hold (controlled recovery)
            Eigen::Vector3d chamber = right_foot_hold + Eigen::Vector3d(-0.06, -0.01, 0.15);
            Eigen::Vector3d extend  = right_foot_hold + Eigen::Vector3d(0.35, 0.00, 0.22);
            if (t_kick <= 1.5) {
              // stabilize
            } else if (t_kick <= 3.0) {
              const double s = smooth(std::clamp((t_kick - 1.5) / 1.5, 0.0, 1.0));
              ref = right_foot_hold + s * (chamber - right_foot_hold);
            } else if (t_kick <= 4.5) {
              const double s = smooth(std::clamp((t_kick - 3.0) / 1.5, 0.0, 1.0));
              ref = chamber + s * (extend - chamber);
            } else if (t_kick <= 6.0) {
              const double s = smooth(std::clamp((t_kick - 4.5) / 1.5, 0.0, 1.0));
              ref = extend + s * (chamber - extend);
            } else if (t_kick <= 7.5) {
              const double s = smooth(std::clamp((t_kick - 6.0) / 1.5, 0.0, 1.0));
              ref = chamber + s * (right_foot_hold - chamber);
            } else {
              // Controlled recovery: return to start pose and hold (stable, no recontact).
              ref = right_foot_hold;
              wbc.enableSwingTask(1, 120.0, 35.0, 12.0);
            }
          }
          wbc.setSwingReference(1, ref, right_foot_rot);
        }
      }

      if (hands_ready && move_hands) {
        // Delay hand motion until after transfer/release so it doesn't block unload.
        const double t_hand = lift_right_foot ? std::max(0.0, t - (right_contact_released ? right_released_t : 999.0)) : t;
        const double s = 0.5 * (1.0 - std::cos(2.0 * M_PI * 0.15 * t_hand));
        Eigen::Vector3d l = left_hand0; Eigen::Vector3d r = right_hand0;
        l.x() += 0.10 * s; l.z() += 0.08 * s; l.y() += 0.04 * s;
        r.x() += 0.06 * std::sin(2.0 * M_PI * 0.2 * t_hand); r.z() += 0.10 * s; r.y() -= 0.04 * s;
        wbc.setFrameReference("left_wrist_yaw_link", l, left_hand_R);
        wbc.setFrameReference("right_wrist_yaw_link", r, right_hand_R);
      }

      // Posture demo: bend knees and/or move both arms via joint references.
      Eigen::VectorXd qref = q0;
      if (kick_demo) {
        // slight crouch for stability margin
        const double c = 0.12;
        qref[3]  += c; qref[9]  += c;      // knees
        qref[4]  -= 0.55*c; qref[10] -= 0.55*c; // ankle pitch
        qref[0]  -= 0.45*c; qref[6]  -= 0.45*c; // hip pitch
      }
      if (bend_knees) {
        const double k = 0.35 * (0.5 * (1.0 - std::cos(2.0 * M_PI * 0.25 * t))); // 0..0.35 rad
        qref[3]  = q0[3]  + k;   // left_knee
        qref[9]  = q0[9]  + k;   // right_knee
        qref[4]  = q0[4]  - 0.5*k; // left_ankle_pitch compensation
        qref[10] = q0[10] - 0.5*k; // right_ankle_pitch compensation
        qref[0]  = q0[0]  - 0.5*k; // left_hip_pitch compensation
        qref[6]  = q0[6]  - 0.5*k; // right_hip_pitch compensation
      }
      if (move_arms) {
        const double s = 0.5 * (1.0 - std::cos(2.0 * M_PI * 0.20 * t));
        qref[15] = q0[15] + 0.8 * s;   // left_shoulder_pitch
        qref[16] = q0[16] + 0.6 * s;   // left_shoulder_roll
        qref[18] = q0[18] - 0.8 * s;   // left_elbow
        qref[22] = q0[22] + 0.8 * std::sin(2.0 * M_PI * 0.20 * t); // right_shoulder_pitch
        qref[23] = q0[23] - 0.6 * s;   // right_shoulder_roll
        qref[25] = q0[25] - 0.8 * s;   // right_elbow
      }
      if (kick_demo) {
        // Natural arm counterbalance + torso/hip coordination during kick.
        auto smooth = [](double s){ return s*s*s*(10.0 + s*(-15.0 + 6.0*s)); };
        double arm_phase = 0.0;   // 0 standing, 1 chamber, 2 extend
        double torso_yaw = 0.0;
        double torso_roll = 0.0;
        if (right_contact_released) {
          const double tk = t - right_released_t;
          if (tk <= 2.0) { arm_phase = 0.25 * smooth(tk/2.0); torso_roll = 0.03 * smooth(tk/2.0); }
          else if (tk <= 4.0) { double s=smooth((tk-2.0)/2.0); arm_phase = 0.25 + 0.35*s; torso_yaw = -0.08*s; torso_roll = 0.03 + 0.03*s; }
          else if (tk <= 6.0) { double s=smooth((tk-4.0)/2.0); arm_phase = 0.60 + 0.40*s; torso_yaw = -0.08 + 0.16*s; torso_roll = 0.06; }
          else if (tk <= 8.0) { double s=smooth((tk-6.0)/2.0); arm_phase = 1.0 - 0.50*s; torso_yaw = 0.08 - 0.12*s; torso_roll = 0.06 - 0.02*s; }
          else if (tk <= 10.0) { double s=smooth((tk-8.0)/2.0); arm_phase = 0.50 - 0.50*s; torso_yaw = -0.04*(1.0-s); torso_roll = 0.04*(1.0-s); }
          else { arm_phase = 0.0; torso_yaw = 0.0; torso_roll=0.0; }
        } else {
          // weight shift preparation: slight arm ready pose
          const double s = smooth(std::clamp((t-0.5)/1.0,0.0,1.0));
          arm_phase = 0.20 * s;
          torso_roll = 0.04 * s; // lean toward support side
        }
        // Right leg kicks -> left arm forward, right arm back (counterbalance)
        qref[15] = q0[15] + 0.7 * arm_phase;   // left shoulder pitch forward
        qref[16] = q0[16] + 0.25 * arm_phase;  // left shoulder roll
        qref[18] = q0[18] - 0.5 * arm_phase;   // left elbow bend
        qref[22] = q0[22] - 0.5 * arm_phase;   // right shoulder pitch back
        qref[23] = q0[23] - 0.25 * arm_phase;  // right shoulder roll
        qref[25] = q0[25] - 0.3 * arm_phase;   // right elbow
        // torso/hip coordination
        qref[12] = q0[12] + torso_yaw;  // waist yaw
        qref[13] = q0[13] + torso_roll; // waist roll
        qref[2]  = q0[2]  + 0.5 * torso_yaw; // left hip yaw subtle
      }
      wbc.setComReference(com_ref); wbc.setPostureReference(qref);
      last_ref_com = com_ref;
      if (!wbc.solve(t, tau, &status)) ++solve_failures;
      ++solves;
      for (int i = 0; i < na; ++i) if (!std::isfinite(tau[i])) ++nonfinite;
      VecX tau_mujoco = VecX::Zero(na); for (int i = 0; i < na; ++i) tau_mujoco[actuator_for_joint[i]] = tau[i];
      for (int a = 0; a < na; ++a) { const double lo=m->actuator_ctrlrange[2*a], hi=m->actuator_ctrlrange[2*a+1]; d->ctrl[a]=std::clamp(tau_mujoco[a],lo,hi); max_tau=std::max(max_tau,std::abs(tau_mujoco[a])); }
    }
    mj_step(m, d);
    for (int i = 0; i < m->nq; ++i) if (!std::isfinite(d->qpos[i])) ++nonfinite;
    const double incl = inclination(d); max_incl = std::max(max_incl, incl);
    const FootForces ff = measureFootForces(m, d); const double total_force = ff.left + ff.right;
    if (t < 0.25) startup_max_force = std::max(startup_max_force, total_force); else max_total_force = std::max(max_total_force, total_force);
    if (t >= std::max(1.0, duration - 1.0)) { hold_left+=ff.left; hold_right+=ff.right; hold_com_y+=wbc.com().y(); hold_com_x+=wbc.com().x(); hold_incl_max=std::max(hold_incl_max,incl); ++hold_count; }
#ifdef RP1_HAS_GLFW_VIEWER
    if (viewer && window) {
      if (k % 10 == 0) {
        traj_actual_right.push_back(wbc.footPosition(1));
        traj_actual_com.push_back(Eigen::Vector3d(d->subtree_com[0], d->subtree_com[1], d->subtree_com[2]));
        traj_ref_com.push_back(last_ref_com);
        // record reference foot position (predicted/commanded)
        if (lift_right_foot || kick_demo) {
          if (right_contact_released) {
            // compute current reference point for trail
            traj_ref_right.push_back(last_ref_right);
          } else {
            traj_ref_right.push_back(wbc.footPosition(1));
          }
        } else {
          traj_ref_right.push_back(wbc.footPosition(1));
        }
        // build predicted future trajectory (next 3s) for right foot
        // (stored as a refreshed segment drawn from current point)
        // We'll draw predicted by recomputing on the fly in render via globals; easier to store here.
      }
      // update last_ref_right for drawing
      if (right_contact_released) {
        // recompute current ref (same formula) for display
        const double t_kick = t - right_released_t;
        Eigen::Vector3d refp = right_foot_hold;
        auto smooth = [](double s){ return s*s*s*(10.0 + s*(-15.0 + 6.0*s)); };
        if (kick_demo) {
          Eigen::Vector3d chamber = right_foot_hold + Eigen::Vector3d(-0.04, -0.01, 0.08);
          Eigen::Vector3d extend  = right_foot_hold + Eigen::Vector3d(0.18, 0.00, 0.08);
          if (t_kick <= 1.5) { }
          else if (t_kick <= 3.0) { const double s=smooth(std::clamp((t_kick-1.5)/1.5,0.0,1.0)); refp = right_foot_hold + s*(chamber-right_foot_hold); }
          else if (t_kick <= 4.5) { const double s=smooth(std::clamp((t_kick-3.0)/1.5,0.0,1.0)); refp = chamber + s*(extend-chamber); }
          else if (t_kick <= 6.0) { const double s=smooth(std::clamp((t_kick-4.5)/1.5,0.0,1.0)); refp = extend + s*(chamber-extend); }
          else if (t_kick <= 7.5) { const double s=smooth(std::clamp((t_kick-6.0)/1.5,0.0,1.0)); refp = chamber + s*(right_foot_hold-chamber); }
          else { refp = right_foot_hold; }
        } else {
          const double p = std::clamp((t_kick - 2.0) / 5.0, 0.0, 1.0);
          const double sq = smooth(p);
          refp.z() += 0.08 * sq; refp.x() += 0.20 * sq;
        }
        last_ref_right = refp;
      } else {
        last_ref_right = wbc.footPosition(1);
      }
      if (k % 10 == 0) render();
    }
#endif
  }

#ifdef RP1_HAS_GLFW_VIEWER
  if (viewer && window) { mjv_freeScene(&scn); mjr_freeContext(&con); glfwDestroyWindow(window); glfwTerminate(); }
#endif

  wbc.mapState(d->qpos, d->qvel);
  const double final_incl = inclination(d); const double base_drift = std::abs(d->qpos[2] - base_z0);
  const Eigen::Vector3d final_com_ref = com0 + Eigen::Vector3d(com_shift_x, (lift_right_foot?0.08:com_shift_y), 0.0);
  const double com_error = (wbc.com() - final_com_ref).norm();
  const double mean_left = hold_count>0?hold_left/hold_count:0.0; const double mean_right = hold_count>0?hold_right/hold_count:0.0;
  const double total_fz = mean_left + mean_right;
  const double support_fraction = total_fz>1e-6 ? std::max(mean_left,mean_right)/total_fz : 0.0;
  const double unloaded_fraction = total_fz>1e-6 ? std::min(mean_left,mean_right)/total_fz : 0.0;
  const double mean_com_y = hold_count>0?hold_com_y/hold_count:wbc.com().y();
  const double mean_com_x = hold_count>0?hold_com_x/hold_count:wbc.com().x();
  const double track_err = (Eigen::Vector2d(mean_com_x, mean_com_y) - Eigen::Vector2d(final_com_ref.x(), final_com_ref.y())).norm();
  std::cout << std::fixed;
  std::cout << "g1 mass_model_check duration=" << d->time << " solves=" << solves << " wbc_period=" << wbc_period << " physics_timestep=" << m->opt.timestep << " actuators=" << na << " weight=" << weight << "\n";
  std::cout << "g1 solve_failures=" << solve_failures << " nonfinite=" << nonfinite << " max_inclination=" << max_incl << " final_inclination=" << final_incl << " base_drift=" << base_drift << " com_error=" << com_error << " max_tau=" << max_tau << "\n";
  std::cout << "g1 hold left_fz=" << mean_left << " right_fz=" << mean_right << " total_fz=" << total_fz << " support_fraction=" << support_fraction << " unloaded_fraction=" << unloaded_fraction << "\n";
  std::cout << "g1 hold mean_com_x=" << mean_com_x << " mean_com_y=" << mean_com_y << " track_err=" << track_err << " hold_max_inclination=" << hold_incl_max << "\n";
  std::cout << "g1 startup_max_force=" << startup_max_force << " maneuver_max_force=" << max_total_force << " maneuver_force_limit_2W=" << 2.0 * weight << "\n";

  const bool standing_pass = solve_failures == 0 && nonfinite == 0 && max_incl < 0.35 && final_incl < 0.10 && base_drift < 0.05 && com_error < 0.02 && solves > 0 && std::abs(m->opt.timestep * wbc_stride - wbc_period) < 1e-9;
  bool transfer_pass = standing_pass;
  if (gate_transfer) {
    transfer_pass = standing_pass && track_err <= 0.02 && support_fraction >= 0.80 && unloaded_fraction <= 0.05 && hold_incl_max < 0.10 && total_fz > 0.9 * weight && total_fz < 1.1 * weight && max_total_force < 2.0 * weight;
    std::cout << (transfer_pass ? "PASS g1_tsid_lateral_com_transfer" : "FAIL g1_tsid_lateral_com_transfer") << "\n";
  }
  const bool pass = gate_transfer ? transfer_pass : standing_pass;
  std::cout << (pass ? "PASS g1_tsid_all_joint_torque_2ms" : "FAIL g1_tsid_all_joint_torque_2ms") << "\n";
  mj_deleteData(d); mj_deleteModel(m);
  return pass ? 0 : 1;
}
