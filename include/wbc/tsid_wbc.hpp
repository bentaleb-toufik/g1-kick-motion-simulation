#pragma once

// TSID (Pinocchio + HQP) model-based whole-body controller for RP1.
//
// This is a model-based inverse-dynamics WBC: given the measured floating-base
// state it solves a hierarchical QP for joint accelerations and contact
// wrenches, and returns the joint torques that realise them. Unlike the
// joint-space posture law it allocates contact forces explicitly, which is the
// authority the legacy walk controller lacks.
//
// Opt-in: built only when RP1_ENABLE_TSID=ON. The default controller path is
// unchanged.

#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace rp1_wbc {
namespace wbc {

struct TsIdWbcConfig {
  std::string urdf_path;
  // URDF by default; Unitree G1 scenes can use the exact same MJCF parsed by
  // MuJoCo, avoiding a second robot-description approximation.
  bool use_mjcf = false;
  std::string model_path;
  std::string base_body = "base_link";
  std::string left_foot_frame = "left_ankle_roll_link";
  std::string right_foot_frame = "right_ankle_roll_link";
  // Contact geometry, expressed in each ankle_roll_link frame.
  double sole_offset_z = -0.045;  // capsule axis (-0.035) minus radius (0.01)
  double foot_back = 0.05;
  double foot_front = 0.20;
  double foot_half_width = 0.04;
  double friction = 0.5;
  double max_normal_force = 10000.0;

  double com_weight = 1.0;
  double com_kp = 100.0;
  double com_kd = 20.0;
  double posture_weight = 1e-2;
  double posture_kp = 50.0;
  double posture_kd = 10.0;
  double contact_motion_weight = 1e3;
  double contact_force_regularization = 1e-4;

  // In single support the base orientation is otherwise an unconstrained DOF:
  // the CoM task fixes the CoM but nothing commands torso attitude. This task
  // is angular-only (linear part masked out) so it cannot fight the CoM task.
  bool base_orientation_task = true;
  double base_orientation_weight = 1.0;
  double base_orientation_kp = 50.0;
  double base_orientation_kd = 10.0;
};

class TsIdWbc {
 public:
  explicit TsIdWbc(TsIdWbcConfig config);
  ~TsIdWbc();

  TsIdWbc(const TsIdWbc&) = delete;
  TsIdWbc& operator=(const TsIdWbc&) = delete;

  bool init(std::string* error);
  // Rebuild the formulation from the original configuration. Used at a gait
  // phase boundary to return to a clean double-support QP after a swing task;
  // the caller must map the measured state again immediately afterwards.
  bool reset(std::string* error);

  int nq() const;
  int nv() const;
  int na() const;

  // Map a MuJoCo free-joint state into Pinocchio convention.
  // MuJoCo quaternion is (w,x,y,z) and the free-joint linear velocity is
  // world-frame; Pinocchio uses (x,y,z,qx,qy,qz,qw) and a base-local linear
  // velocity. Actuated joint order is identical in both models.
  void mapState(const double* qpos, const double* qvel);

  const Eigen::VectorXd& q() const;
  const Eigen::VectorXd& v() const;

  // CoM reference (world frame). Zero velocity/acceleration when omitted.
  void setComReference(const Eigen::Vector3d& position,
                       const Eigen::Vector3d& velocity = Eigen::Vector3d::Zero(),
                       const Eigen::Vector3d& acceleration = Eigen::Vector3d::Zero());
  // Posture reference in actuated-joint order (na entries).
  void setPostureReference(const Eigen::VectorXd& q_actuated);

  const Eigen::Vector3d& com() const;
  const Eigen::Vector3d& comVelocity() const;

  // Solve the HQP for the currently mapped state. Returns joint torques in
  // MuJoCo actuator order. Returns false and zeroes tau on solver failure.
  bool solve(double time, Eigen::VectorXd& tau, std::string* status);

  // Additional 6D frame task for arms or simultaneous locomanipulation.
  bool enableFrameTask(const std::string& frame, double weight, double kp, double kd);
  bool removeFrameTask(const std::string& frame, double transition);
  void setFrameReference(const std::string& frame, const Eigen::Vector3d& position,
                         const Eigen::Matrix3d& rotation);

  // Measured external 6D wrench on a frame, expressed local-world-oriented.
  // `wrench` order follows Pinocchio/TSID: [force; moment]. No object mass is
  // inferred; callers must measure/supply it.
  bool addMeasuredWrench(const std::string& frame, const Eigen::Matrix<double, 6, 1>& wrench);
  void setMeasuredWrench(const std::string& frame, const Eigen::Matrix<double, 6, 1>& wrench);

  // Single-support support. foot: 0 = left, 1 = right.
  // Release a rigid contact over transition seconds, then drive the freed foot
  // with a 6D SE3 task instead of the contact constraint.
  bool releaseContact(int foot, double transition);
  // Re-add a previously released contact (e.g. after touchdown).
  bool reAddContact(int foot, double transition);
  bool removeSwingTask(int foot, double transition);
  // angular=false masks the task to translation only: constraining swing-foot
  // orientation as well steals lift authority from the other tasks.
  bool enableSwingTask(int foot, double weight, double kp, double kd,
                       bool angular = false);
  void setSwingReference(int foot, const Eigen::Vector3d& position,
                         const Eigen::Matrix3d& rotation);
  // World-frame foot pose of the ankle_roll_link frame, from the last mapState.
  Eigen::Vector3d footPosition(int foot) const;
  Eigen::Matrix3d footRotation(int foot) const;
  // Sole height above the contact plane (foot z + sole_offset_z).
  double soleHeight(int foot) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace wbc
}  // namespace rp1_wbc
