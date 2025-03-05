/**
 * Source: https://github.com/koide3/hdl_people_tracking
 **/
#pragma once

#include <Eigen/Dense>

namespace kkl{
  namespace alg{

/*****************************************************
 * Kalman filter
 * T : type of scalar
 * stateDim : dimension of the state
 * inputDim : dimension of the input
 * measurementDim : dimension of the observation
*****************************************************/
template<typename T, int stateDim, int inputDim, int measurementDim>
class ExtendedKalmanFilter{
  const static int N = stateDim;
  const static int M = inputDim;
  const static int K = measurementDim;

  typedef Eigen::Matrix<T, N, 1> VectorN;
  typedef Eigen::Matrix<T, M, 1> VectorM;
  typedef Eigen::Matrix<T, K, 1> VectorK;
  typedef Eigen::Matrix<T, N, N> MatrixNN;
  typedef Eigen::Matrix<T, K, K> MatrixKK;
public: 
// Function types for the nonlinear functions and their Jacobians:
      // State transition function: f(x, u)
      using StateTransitionFunction = std::function<VectorN(const VectorN&, const VectorM&)>;
      // Jacobian of f with respect to x: F = df/dx
      using StateTransitionJacobian = std::function<MatrixNN(const VectorN&, const VectorM&)>;
      // Measurement function: h(x)
      using MeasurementFunction = std::function<VectorK(const VectorN&)>;
      // Jacobian of h with respect to x: H = dh/dx
      using MeasurementJacobian = std::function<Eigen::Matrix<T, K, N>(const VectorN&)>;

      /*****************************************************************
       * Constructor
       * processNoise       : process noise covariance matrix (Q)
       * measurementNoise   : measurement noise covariance matrix (R)
       * initialState       : initial state estimate
       * initialCov         : initial state covariance
       * f                  : nonlinear state transition function
       * f_jac              : Jacobian of the state transition function
       * h                  : nonlinear measurement function
       * h_jac              : Jacobian of the measurement function
      *****************************************************************/
      ExtendedKalmanFilter( const MatrixNN& processNoise,
                            const MatrixKK& measurementNoise,
                            const VectorN& initialState,
                            const MatrixNN& initialCov,
                            StateTransitionFunction f,
                            StateTransitionJacobian f_jac,
                            MeasurementFunction h,
                            MeasurementJacobian h_jac )
       : Q(processNoise),
         R(measurementNoise),
         state(initialState),
         covariance(initialCov),
         f(f),
         f_jac(f_jac),
         h(h),
         h_jac(h_jac)
      {}
      EIGEN_MAKE_ALIGNED_OPERATOR_NEW

      /*****************************************************************
       * Predict
       * control : control input
       * 
       * Applies the nonlinear state transition and updates the covariance
       * using the Jacobian of the state transition.
      *****************************************************************/
      void predict( const VectorM& control ) {
        // Propagate the state with the nonlinear function.
        state = f(state, control);
        // Compute the Jacobian of f with respect to the state.
        MatrixNN F = f_jac(state, control);
        // Update the state covariance.
        covariance = F * covariance * F.transpose() + Q;
      }

      /*****************************************************************
       * Correct
       * measurement : measurement vector
       * 
       * Uses the measurement function and its Jacobian to update
       * the state estimate and covariance.
      *****************************************************************/
      void correct( const VectorK& measurement ) {
        // Compute the Jacobian of the measurement function.
        auto H = h_jac(state);
        // Innovation covariance
        MatrixKK S = H * covariance * H.transpose() + R;
        // Compute the Kalman gain.
        auto K_gain = covariance * H.transpose() * S.inverse();
        // Update the state estimate using the innovation.
        state = state + K_gain * (measurement - h(state));
        // Update the state covariance.
        covariance = (MatrixNN::Identity() - K_gain * H) * covariance;
      }

      // Getters
      const VectorN& getState() const { return state; }
      const MatrixNN& getCovariance() const { return covariance; }

    private:
      VectorN state;         // current state estimate
      MatrixNN covariance;   // current covariance estimate
      MatrixNN Q;            // process noise covariance
      MatrixKK R;            // measurement noise covariance
// Nonlinear functions and their Jacobians
      StateTransitionFunction f;
      StateTransitionJacobian f_jac;
      MeasurementFunction h;
      MeasurementJacobian h_jac;
    };

  } // namespace alg
} // namespace kkl
