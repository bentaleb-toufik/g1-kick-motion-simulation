#include "wbc/tsid_wbc.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <utility>

#include <Eigen/Geometry>
#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/parsers/mjcf.hpp>
#include <tsid/contacts/contact-6d.hpp>
#include <tsid/contacts/measured-6d-wrench.hpp>
#include <tsid/formulations/inverse-dynamics-formulation-acc-force.hpp>
#include <tsid/robots/robot-wrapper.hpp>
#include <tsid/solvers/solver-HQP-factory.hpp>
#include <tsid/tasks/task-actuation-bounds.hpp>
#include <tsid/tasks/task-com-equality.hpp>
#include <tsid/tasks/task-joint-posture.hpp>
#include <tsid/tasks/task-se3-equality.hpp>
#include <tsid/trajectories/trajectory-base.hpp>

namespace rp1_wbc {
namespace wbc {
namespace {
using VecX = Eigen::VectorXd;
using MatX = Eigen::MatrixXd;
}  // namespace

struct TsIdWbc::Impl {
  explicit Impl(TsIdWbcConfig cfg) : config(std::move(cfg)) {}

  TsIdWbcConfig config;
  std::unique_ptr<tsid::robots::RobotWrapper> robot;
  std::unique_ptr<pinocchio::Data> data;
  std::unique_ptr<tsid::InverseDynamicsFormulationAccForce> id;
  std::unique_ptr<tsid::contacts::Contact6d> contact_left;
  std::unique_ptr<tsid::contacts::Contact6d> contact_right;
  std::unique_ptr<tsid::tasks::TaskComEquality> com_task;
  std::unique_ptr<tsid::tasks::TaskJointPosture> posture_task;
  std::unique_ptr<tsid::tasks::TaskActuationBounds> bounds_task;
  std::unique_ptr<tsid::tasks::TaskSE3Equality> swing_task[2];
  std::unique_ptr<tsid::tasks::TaskSE3Equality> base_task;
  std::map<std::string, std::unique_ptr<tsid::tasks::TaskSE3Equality>> frame_tasks;
  std::map<std::string, std::unique_ptr<tsid::contacts::Measured6Dwrench>> measured_wrenches;
  bool base_reference_captured = false;
  std::unique_ptr<tsid::solvers::SolverHQPBase> solver;

  VecX q, v;
  Eigen::Vector3d com = Eigen::Vector3d::Zero();
  Eigen::Vector3d com_velocity = Eigen::Vector3d::Zero();
  bool ready = false;
};

TsIdWbc::TsIdWbc(TsIdWbcConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}
TsIdWbc::~TsIdWbc() = default;

int TsIdWbc::nq() const { return impl_->robot ? impl_->robot->nq() : 0; }
int TsIdWbc::nv() const { return impl_->robot ? impl_->robot->nv() : 0; }
int TsIdWbc::na() const { return impl_->robot ? impl_->robot->na() : 0; }
const Eigen::VectorXd& TsIdWbc::q() const { return impl_->q; }
const Eigen::VectorXd& TsIdWbc::v() const { return impl_->v; }
const Eigen::Vector3d& TsIdWbc::com() const { return impl_->com; }
const Eigen::Vector3d& TsIdWbc::comVelocity() const { return impl_->com_velocity; }

bool TsIdWbc::init(std::string* error) {
  try {
    if (impl_->config.use_mjcf) {
      pinocchio::Model model;
      pinocchio::mjcf::buildModel(impl_->config.model_path,
                                  pinocchio::JointModelFreeFlyer(), model, false);
      impl_->robot = std::make_unique<tsid::robots::RobotWrapper>(
          model, tsid::robots::RobotWrapper::FLOATING_BASE_SYSTEM, false);
    } else {
      impl_->robot = std::make_unique<tsid::robots::RobotWrapper>(
          impl_->config.urdf_path, std::vector<std::string>{},
          pinocchio::JointModelFreeFlyer(), false);
    }
    auto& robot = *impl_->robot;
    impl_->data = std::make_unique<pinocchio::Data>(robot.model());
    impl_->q = VecX::Zero(robot.nq());
    impl_->v = VecX::Zero(robot.nv());
    impl_->q[6] = 1.0;

    impl_->id = std::make_unique<tsid::InverseDynamicsFormulationAccForce>(
        "rp1-tsid", robot, false);

    // Contact polygon in each ankle_roll_link frame.
    const auto& c = impl_->config;
    MatX points(3, 4);
    points << -c.foot_back, c.foot_front, c.foot_front, -c.foot_back,
              -c.foot_half_width, -c.foot_half_width, c.foot_half_width, c.foot_half_width,
              c.sole_offset_z, c.sole_offset_z, c.sole_offset_z, c.sole_offset_z;
    const VecX normal = (VecX(3) << 0.0, 0.0, 1.0).finished();

    impl_->contact_left = std::make_unique<tsid::contacts::Contact6d>(
        "contact_left", robot, "left_ankle_roll_link", points, normal, c.friction,
        0.0, c.max_normal_force);
    impl_->contact_right = std::make_unique<tsid::contacts::Contact6d>(
        "contact_right", robot, "right_ankle_roll_link", points, normal, c.friction,
        0.0, c.max_normal_force);
    impl_->id->addRigidContact(*impl_->contact_left, c.contact_force_regularization,
                               c.contact_motion_weight, 0);
    impl_->id->addRigidContact(*impl_->contact_right, c.contact_force_regularization,
                               c.contact_motion_weight, 0);

    impl_->com_task = std::make_unique<tsid::tasks::TaskComEquality>("com", robot);
    impl_->com_task->Kp(VecX::Constant(3, c.com_kp));
    impl_->com_task->Kd(VecX::Constant(3, c.com_kd));
    impl_->id->addMotionTask(*impl_->com_task, c.com_weight, 1);

    const int na = robot.na();
    impl_->posture_task = std::make_unique<tsid::tasks::TaskJointPosture>("posture", robot);
    impl_->posture_task->Kp(VecX::Constant(na, c.posture_kp));
    impl_->posture_task->Kd(VecX::Constant(na, c.posture_kd));
    impl_->id->addMotionTask(*impl_->posture_task, c.posture_weight, 1);

    if (c.base_orientation_task) {
      impl_->base_task = std::make_unique<tsid::tasks::TaskSE3Equality>(
          "base_orientation", robot, impl_->config.base_body);
      VecX mask = VecX::Zero(6);
      mask.tail<3>().setOnes();  // angular only; leave translation to the CoM task
      impl_->base_task->setMask(mask);
      impl_->base_task->Kp(VecX::Constant(6, c.base_orientation_kp));
      impl_->base_task->Kd(VecX::Constant(6, c.base_orientation_kd));
      impl_->id->addMotionTask(*impl_->base_task, c.base_orientation_weight, 1);
    }

    VecX lb = VecX::Constant(na, -140.0), ub = VecX::Constant(na, 140.0);
    for (pinocchio::JointIndex j = 0; j < robot.model().njoints; ++j) {
      const auto& joint = robot.model().joints[j];
      if (joint.nv() != 1) continue;
      const int idx = joint.idx_v();
      const int a = idx - 6;  // free-flyer occupies nv=6
      if (a < 0 || a >= na) continue;
      const double e = std::abs(robot.model().effortLimit[idx]);
      if (e > 0.0 && std::isfinite(e)) {
        lb[a] = -e;
        ub[a] = e;
      }
    }
    impl_->bounds_task = std::make_unique<tsid::tasks::TaskActuationBounds>("bounds", robot);
    impl_->bounds_task->setBounds(lb, ub);
    impl_->id->addActuationTask(*impl_->bounds_task, 1.0, 0);

    impl_->solver.reset(tsid::solvers::SolverHQPFactory::createNewSolver(
        tsid::solvers::SOLVER_HQP_EIQUADPROG, "eiquadprog"));
    if (!impl_->solver) {
      if (error) *error = "SolverHQPFactory returned null";
      return false;
    }

    // Neutral references so the first solve is well posed even before the
    // caller sets a reference.
    impl_->robot->computeAllTerms(*impl_->data, impl_->q, impl_->v);
    setComReference(impl_->robot->com(*impl_->data));
    setPostureReference(VecX::Zero(na));

    impl_->ready = true;
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool TsIdWbc::reset(std::string* error) {
  const TsIdWbcConfig config = impl_->config;
  impl_ = std::make_unique<Impl>(config);
  return init(error);
}

void TsIdWbc::mapState(const double* qpos, const double* qvel) {
  auto& impl = *impl_;
  const int na = impl.robot->na();
  // Base position and quaternion: MuJoCo (w,x,y,z) -> Pinocchio (x,y,z,qx,qy,qz,qw).
  impl.q[0] = qpos[0];
  impl.q[1] = qpos[1];
  impl.q[2] = qpos[2];
  impl.q[3] = qpos[4];
  impl.q[4] = qpos[5];
  impl.q[5] = qpos[6];
  impl.q[6] = qpos[3];
  for (int i = 0; i < na; ++i) impl.q[7 + i] = qpos[7 + i];

  const Eigen::Quaterniond quat(qpos[3], qpos[4], qpos[5], qpos[6]);
  const Eigen::Matrix3d R = quat.normalized().toRotationMatrix();
  // MuJoCo free-joint linear velocity is world-frame; Pinocchio is base-local.
  impl.v.head<3>() = R.transpose() * Eigen::Vector3d(qvel[0], qvel[1], qvel[2]);
  impl.v[3] = qvel[3];
  impl.v[4] = qvel[4];
  impl.v[5] = qvel[5];
  for (int i = 0; i < na; ++i) impl.v[6 + i] = qvel[6 + i];

  impl.robot->computeAllTerms(*impl.data, impl.q, impl.v);
  impl.com = impl.robot->com(*impl.data);
  impl.com_velocity = impl.robot->com_vel(*impl.data);

  if (impl.base_task && !impl.base_reference_captured) {
    // Hold the torso attitude measured at the first mapped state.
    const auto fid = impl.robot->model().getFrameId(impl.config.base_body);
    impl.base_task->setReference(impl.robot->framePosition(*impl.data, fid));
    impl.base_reference_captured = true;
  }
}

void TsIdWbc::setComReference(const Eigen::Vector3d& position,
                              const Eigen::Vector3d& velocity,
                              const Eigen::Vector3d& acceleration) {
  tsid::trajectories::TrajectorySample ref;
  ref.resize(3);
  ref.setValue(position);
  ref.setDerivative(velocity);
  ref.setSecondDerivative(acceleration);
  impl_->com_task->setReference(ref);
}

void TsIdWbc::setPostureReference(const Eigen::VectorXd& q_actuated) {
  tsid::trajectories::TrajectorySample ref;
  ref.resize(q_actuated.size());
  ref.setValue(q_actuated);
  ref.setDerivative(VecX::Zero(q_actuated.size()));
  ref.setSecondDerivative(VecX::Zero(q_actuated.size()));
  impl_->posture_task->setReference(ref);
}

bool TsIdWbc::solve(double time, Eigen::VectorXd& tau, std::string* status) {
  auto& impl = *impl_;
  const int na = impl.robot->na();
  tau = VecX::Zero(na);
  if (!impl.ready) {
    if (status) *status = "not_initialised";
    return false;
  }
  try {
    const tsid::solvers::HQPData& hqp = impl.id->computeProblemData(time, impl.q, impl.v);
    const tsid::solvers::HQPOutput out = impl.solver->solve(hqp);
    if (out.status != tsid::solvers::HQP_STATUS_OPTIMAL) {
      if (status) *status = "hqp_status_" + std::to_string(out.status);
      return false;
    }
    tau = impl.id->getActuatorForces(out);
    if (!tau.allFinite()) {
      tau = VecX::Zero(na);
      if (status) *status = "non_finite_torque";
      return false;
    }
    if (status) *status = "ok";
    return true;
  } catch (const std::exception& e) {
    tau = VecX::Zero(na);
    if (status) *status = std::string("exception:") + e.what();
    return false;
  }
}

namespace {
const char* kFootFrames[2] = {"left_ankle_roll_link", "right_ankle_roll_link"};
const char* kContactNames[2] = {"contact_left", "contact_right"};
}  // namespace

bool TsIdWbc::releaseContact(int foot, double transition) {
  if (foot < 0 || foot > 1 || !impl_->ready) return false;
  try {
    return impl_->id->removeRigidContact(kContactNames[foot], transition);
  } catch (const std::exception&) {
    return false;
  }
}

bool TsIdWbc::enableFrameTask(const std::string& frame, double weight, double kp, double kd) {
  if (!impl_->ready) return false;
  try {
    if (impl_->frame_tasks.count(frame)) {
      impl_->id->removeTask("frame_" + frame, 0.0);
    }
    auto task = std::make_unique<tsid::tasks::TaskSE3Equality>("frame_" + frame, *impl_->robot, frame);
    task->Kp(VecX::Constant(6, kp));
    task->Kd(VecX::Constant(6, kd));
    impl_->id->addMotionTask(*task, weight, 1);
    impl_->frame_tasks[frame] = std::move(task);
    return true;
  } catch (const std::exception&) { return false; }
}

bool TsIdWbc::removeFrameTask(const std::string& frame, double transition) {
  if (!impl_->ready || !impl_->frame_tasks.count(frame)) return false;
  try {
    const bool ok = impl_->id->removeTask("frame_" + frame, transition);
    impl_->frame_tasks.erase(frame);
    return ok;
  } catch (const std::exception&) { return false; }
}

void TsIdWbc::setFrameReference(const std::string& frame, const Eigen::Vector3d& position,
                                const Eigen::Matrix3d& rotation) {
  auto it = impl_->frame_tasks.find(frame);
  if (it == impl_->frame_tasks.end() || !it->second) return;
  it->second->setReference(pinocchio::SE3(rotation, position));
}

bool TsIdWbc::addMeasuredWrench(const std::string& frame,
                                const Eigen::Matrix<double, 6, 1>& wrench) {
  if (!impl_->ready) return false;
  try {
    auto measured = std::make_unique<tsid::contacts::Measured6Dwrench>(
        "measured_" + frame, *impl_->robot, frame);
    measured->useLocalFrame(false);  // local-world-oriented
    measured->setMeasuredContactForce(wrench);
    impl_->id->addMeasuredForce(*measured);
    impl_->measured_wrenches[frame] = std::move(measured);
    return true;
  } catch (const std::exception&) { return false; }
}

void TsIdWbc::setMeasuredWrench(const std::string& frame,
                                const Eigen::Matrix<double, 6, 1>& wrench) {
  auto it = impl_->measured_wrenches.find(frame);
  if (it != impl_->measured_wrenches.end() && it->second) it->second->setMeasuredContactForce(wrench);
}

bool TsIdWbc::reAddContact(int foot, double transition) {
  if (foot < 0 || foot > 1 || !impl_->ready) return false;
  try {
    const auto& c = impl_->config;
    const bool ok = impl_->id->addRigidContact(
        foot == 0 ? *impl_->contact_left : *impl_->contact_right,
        c.contact_force_regularization, c.contact_motion_weight, 0);
    (void)transition;
    return ok;
  } catch (const std::exception&) {
    return false;
  }
}

bool TsIdWbc::removeSwingTask(int foot, double transition) {
  if (foot < 0 || foot > 1 || !impl_->ready) return false;
  try {
    const char* name = foot == 0 ? "swing_left" : "swing_right";
    return impl_->id->removeTask(name, transition);
  } catch (const std::exception&) {
    return false;
  }
}

bool TsIdWbc::enableSwingTask(int foot, double weight, double kp, double kd,
                              bool angular) {
  if (foot < 0 || foot > 1 || !impl_->ready) return false;
  try {
    if (!impl_->swing_task[foot]) {
      impl_->swing_task[foot] = std::make_unique<tsid::tasks::TaskSE3Equality>(
          foot == 0 ? "swing_left" : "swing_right", *impl_->robot, kFootFrames[foot]);
      impl_->swing_task[foot]->Kp(VecX::Constant(6, kp));
      impl_->swing_task[foot]->Kd(VecX::Constant(6, kd));
    }
    VecX mask = VecX::Ones(6);
    if (!angular) mask.tail<3>().setZero();
    impl_->swing_task[foot]->setMask(mask);
    impl_->id->addMotionTask(*impl_->swing_task[foot], weight, 1);
    setSwingReference(foot, footPosition(foot), footRotation(foot));
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

void TsIdWbc::setSwingReference(int foot, const Eigen::Vector3d& position,
                                const Eigen::Matrix3d& rotation) {
  if (foot < 0 || foot > 1 || !impl_->swing_task[foot]) return;
  pinocchio::SE3 target(rotation, position);
  impl_->swing_task[foot]->setReference(target);
}

Eigen::Vector3d TsIdWbc::footPosition(int foot) const {
  const auto fid = impl_->robot->model().getFrameId(kFootFrames[foot]);
  return impl_->robot->framePosition(*impl_->data, fid).translation();
}

Eigen::Matrix3d TsIdWbc::footRotation(int foot) const {
  const auto fid = impl_->robot->model().getFrameId(kFootFrames[foot]);
  return impl_->robot->framePosition(*impl_->data, fid).rotation();
}

double TsIdWbc::soleHeight(int foot) const {
  return footPosition(foot).z() + impl_->config.sole_offset_z;
}

}  // namespace wbc
}  // namespace rp1_wbc
