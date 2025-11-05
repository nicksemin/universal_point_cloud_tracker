#pragma once

#include <Eigen/Dense>
#include <boost/any.hpp>

#include <rclcpp/rclcpp.hpp>
#include <math/gaussian.hpp>
#include "kalman_filter/kalman_filter.hpp"
#include "correctionless_kalman_filter/correctionless_kalman_filter.hpp"

namespace hdl_people_tracking {

/**
 * @brief EKF-based tracker with a constant velocity model.
 *
 * The state is [x, y, z, vx, vy, vz]^T. The nonlinear state transition
 * uses dt (passed in via the control vector) to update the position as:
 *    pos_new = pos + vel * dt
 * while the velocity remains constant.
 * The measurement function returns the position.
 */
class KalmanTracker {
  // Use the ExtendedKalmanFilter from the kkl::alg namespace
  typedef kkl::alg::ExtendedKalmanFilter<double, 6, 2, 3> ExtendedKalmanFilter;
  typedef kkl::alg::CorrectionlessKalmanFilter<double, 6, 2, 3> CorrectionlessKalmanFilter;
public:
  /**
   * @brief constructor
   * @param id            tracker ID
   * @param time          timestamp
   * @param init_pos      initial position
   * @param associated    associated detection
   */
  KalmanTracker(long id, const rclcpp::Time& time, const Eigen::Vector3d& init_pos, boost::any associated = boost::any(), bool from_handover = false)
    : id_(id),
      correction_count(0),
      init_time(time),
      last_prediction_time(time),
      last_correction_time(time),
      last_associated(associated),
      total_distance_traversed_(0.0),
      last_position_(init_pos),
      initial_position_(init_pos),
      avgVelocity_(Eigen::Vector3d::Zero()),
      other_lidar_transform_(Eigen::Isometry3d::Identity()),  // Initialize the static transform
      isRemoved(false),
      from_other_lidar_(from_handover),
      was_handed_over_(false),
      logged_first_detection_(false),
      logged_lost_(false)
  {
    // Definitions for correctionless LKF
    Eigen::Matrix<double, 6, 6> transition = Eigen::Matrix<double, 6, 6>::Identity();
    Eigen::Matrix<double, 6, 2> control = Eigen::Matrix<double, 6, 2>::Zero();
    Eigen::Matrix<double, 3, 6> measurement = Eigen::Matrix<double, 3, 6>::Zero();
    measurement.block<3, 3>(0, 0).setIdentity() * 0.2;
    // Process noise covariance matrix Q (6x6)
    Eigen::Matrix<double, 6, 6> process_noise = Eigen::Matrix<double, 6, 6>::Zero();
    process_noise.topLeftCorner(3, 3) = Eigen::Matrix3d::Identity() * 0.03;
    process_noise.bottomRightCorner(3, 3) = Eigen::Matrix3d::Identity() * 0.01;

    // Measurement noise covariance matrix R (3x3)
    Eigen::Matrix3d measurement_noise = Eigen::Matrix3d::Identity() * 0.2;

    // Initial state (mean): position initialized with init_pos and zero velocity
    Eigen::Matrix<double, 6, 1> mean = Eigen::Matrix<double, 6, 1>::Zero();
    mean.head<3>() = init_pos;
    // Initial state covariance
    Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Identity() * 0.1;
    // Define the nonlinear state transition and measurement functions.
    // Control vector is of size 2: u(0) holds dt, u(1) is unused.
    auto f = [](const Eigen::VectorXd& x, const Eigen::VectorXd& u) -> Eigen::VectorXd {
      double dt = u(0);
      Eigen::VectorXd x_new(6);
      // Position update: pos_new = pos + vel * dt
      x_new.head<3>() = x.head<3>() + x.tail<3>() * dt;
      // Velocity remains unchanged (constant velocity)
      x_new.tail<3>() = x.tail<3>();
      return x_new;
    };

    auto f_jac = [](const Eigen::VectorXd& x, const Eigen::VectorXd& u) -> Eigen::MatrixXd {
      double dt = u(0);
      Eigen::MatrixXd F = Eigen::MatrixXd::Identity(6, 6);
      // Derivative of position with respect to velocity is dt.
      F.block<3,3>(0,3) = Eigen::Matrix3d::Identity() * dt;
      return F;
    };

    // Measurement function: returns the position (first three state elements)
    auto h = [](const Eigen::VectorXd& x) -> Eigen::VectorXd {
      return x.head<3>();
    };

    auto h_jac = [](const Eigen::VectorXd& x) -> Eigen::MatrixXd {
      Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, 6);
      H.block<3,3>(0,0) = Eigen::Matrix3d::Identity();
      return H;
    };

    // Create the EKF instance using the nonlinear functions.
    kalman_filter.reset(new ExtendedKalmanFilter(process_noise, measurement_noise, mean, cov, f, f_jac, h, h_jac));
    correctionless_kalman_filter.reset(new CorrectionlessKalmanFilter(transition, control, measurement, process_noise, measurement_noise, mean, cov));
  }
  ~KalmanTracker() {}

  using Ptr = std::shared_ptr<KalmanTracker>;

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
public:
  /**
   * @brief Predict the current state.
   * @param time    current time.
   */
  void predict(const rclcpp::Time& time) { 
    double difftime = (time - last_prediction_time).seconds();
    difftime = std::max(0.001, difftime);


    if (!isRemoved) {
      // Build control vector: first element is dt, second is unused.
      Eigen::Matrix<double, 2, 1> control;
      control << difftime, 0.0;

      kalman_filter->predict(control);
      last_associated = boost::any();
    } else {
      correctionless_kalman_filter->transitionMatrix(0, 3) = difftime;
      correctionless_kalman_filter->transitionMatrix(1, 4) = difftime;
      correctionless_kalman_filter->transitionMatrix(2, 5) = difftime;
      correctionless_kalman_filter->predict(Eigen::Matrix<double, 2, 1>::Zero());
    }
    last_prediction_time = time;
  }
/**
   * @brief Correct the state with an observation.
   * @param time         current time.
   * @param pos          observed position.
   * @param associated   associated detection.
   */
  void correct(const rclcpp::Time& time, const Eigen::Vector3d& pos, boost::any associated = boost::any()) {
    if (!isRemoved) {
      kalman_filter->correct(pos);

      Eigen::Vector3d new_position = kalman_filter->getState().head<3>();
      double distance = (new_position - last_position_).norm();
      total_distance_traversed_ += distance;
      last_position_ = new_position; 

      avgVelocity_ = (position() - initial_position_)/(last_correction_time - init_time).seconds();

      correction_count++;    
      last_correction_time = time;
      last_associated = associated;
    }
  }

public:
  // Setter to allow the node to set the transform.
  void setOtherLidarTransform(const Eigen::Isometry3d &tf) {
      other_lidar_transform_ = tf;
  }
  
  long id() const {
    return id_;
  }

  rclcpp::Duration age(const rclcpp::Time& time) const {
    return (time - init_time);
  }

  const rclcpp::Time& lastCorrectionTime() const {
    return last_correction_time;
  }

  const boost::any& lastAssociated() const {
    return last_associated;
  }

  Eigen::Vector3d position() const {
    return (!isRemoved) ? kalman_filter->getState().head<3>() : correctionless_kalman_filter->getMean().head<3>();
  }

  Eigen::Vector3d velocity() const {
    return (!isRemoved) ? kalman_filter->getState().tail<3>() : correctionless_kalman_filter->getMean().tail<3>();
  }

  Eigen::Vector3d averageVelocity() const {
    return avgVelocity_;
  }

  double totalDistanceTraveled() const {
    return total_distance_traversed_;
  }

  rclcpp::Time initTime() const {
    return init_time;
  }

  bool isRemovedTrack() const {
    return isRemoved;
  }

  bool isFromOtherLidar() const {
    return from_other_lidar_;
  }

  void setWasHandedOver(bool handed_over) {
    was_handed_over_ = handed_over;
  }

  bool wasHandedOver() const {
    return was_handed_over_;
  }

  bool hasLoggedFirstDetection() const {
    return logged_first_detection_;
  }

  void setLoggedFirstDetection(bool logged) {
    logged_first_detection_ = logged;
  }

  bool hasLoggedLost() const {
    return logged_lost_;
  }

  void setLoggedLost(bool logged) {
    logged_lost_ = logged;
  }

  Eigen::Matrix3d positionCov() const {
    return kalman_filter->getCovariance().block<3, 3>(0, 0);
  }

  Eigen::Matrix3d velocityCov() const {
    return kalman_filter->getCovariance().block<3, 3>(3, 3);
  }

  double squaredMahalanobisDistance(const Eigen::Vector3d& p) const {
    return kkl::math::squaredMahalanobisDistance<double, 3>(
          kalman_filter->getState().head<3>(),
          kalman_filter->getCovariance().block<3, 3>(0, 0),
          p);
  }

  int correctionCount() const {
    return correction_count;
  }

  void setAsRemoved() {
    isRemoved = true;
    // Transfer current state from EKF to correctionless filter
    correctionless_kalman_filter->setMean(kalman_filter->getState());
    correctionless_kalman_filter->setCov(kalman_filter->getCovariance());
  }

  bool in_other_fov(double pointcloud_radius) {
  try {
      // Transform this tracker's position to the other lidar's frame.
      Eigen::Vector3d pos_in_other = other_lidar_transform_ * position();
      // Since the sensor's center is at (0,0,0) in its own frame, check if the distance
      // from the origin is within the radius.
      return (pos_in_other.norm() <= pointcloud_radius);
  } catch (const std::exception &e) {
      RCLCPP_ERROR(rclcpp::get_logger("KalmanTracker"), "Error reading transform: %s", e.what());
  }
  return false;
}

private:
  long id_;

  int correction_count;
  rclcpp::Time init_time;              // time when the tracker was initialized
  rclcpp::Time last_prediction_time;   // time when prediction was performed
  rclcpp::Time last_correction_time;   // time when correction was performed

  boost::any last_associated;          // associated detection data

  double total_distance_traversed_;
  Eigen::Vector3d last_position_;
  Eigen::Vector3d initial_position_;
  Eigen::Vector3d avgVelocity_;
  // Static transform that will be read from a parameter.
  Eigen::Isometry3d other_lidar_transform_;

  bool isRemoved;
  bool from_other_lidar_;    // Track originated from another LiDAR handover
  bool was_handed_over_;     // Track was handed over to another LiDAR
  bool logged_first_detection_;  // Track first detection has been logged
  bool logged_lost_;         // Track lost event has been logged

  std::unique_ptr<ExtendedKalmanFilter> kalman_filter;
  std::unique_ptr<CorrectionlessKalmanFilter> correctionless_kalman_filter;
};
}