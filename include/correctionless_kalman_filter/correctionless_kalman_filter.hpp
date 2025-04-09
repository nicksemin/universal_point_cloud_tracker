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
class CorrectionlessKalmanFilter {
  const static int N = stateDim;
  const static int M = inputDim;
  const static int K = measurementDim;

  typedef Eigen::Matrix<T, N, 1> VectorN;
  typedef Eigen::Matrix<T, M, 1> VectorM;
  typedef Eigen::Matrix<T, K, 1> VectorK;
  typedef Eigen::Matrix<T, N, N> MatrixNN;
  typedef Eigen::Matrix<T, N, M> MatrixNM;
  typedef Eigen::Matrix<T, K, K> MatrixKK;
  typedef Eigen::Matrix<T, K, N> MatrixKN;
  typedef Eigen::Matrix<T, N, K> MatrixNK;
public:

  /*****************************************************************
   * constructor
   * transition		 : state transition matrix
   * control			 : input response matrix
   * measurement		 : observation matrix
   * processNoise		 : process noise covariance matrix
   * measurementNoise  : measurement noise covariance matrix
   * mean				 : initial mean
   * cov				 : initial covariance matrix
  *****************************************************************/
  CorrectionlessKalmanFilter( const MatrixNN& transition, const MatrixNM& control, const MatrixKN& measurement, const MatrixNN& processNoise, const MatrixKK& measurementNoise, const VectorN& mean, const MatrixNN& cov )
    : mean( mean ),
    cov( cov ),
    transitionMatrix( transition ),
    controlMatrix( control ),
    measurementMatrix( measurement ),
    processNoiseCov( processNoise ),
    measurementNoiseCov( measurementNoise ){}

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  /*****************************************************************
   * predict
   * control : input
  *****************************************************************/
  void predict( const VectorM& control ){
    const auto& A = transitionMatrix;
    const auto& B = controlMatrix;
    const auto& R = processNoiseCov;

    const auto& u = control;

    mean = A * mean + B * u;
    cov = A * cov * A.transpose() + R;
  }

  /*			getter			*/
  const VectorN& getMean() const { return mean; }
  const MatrixNN& getCov() const { return cov; }

  const MatrixNN& getTransitionMatrix() const { return transitionMatrix; }
  const MatrixNM& getControlMatrix() const { return controlMatrix; }
  const MatrixKN& getMeasurementMatrix() const { return measurementMatrix; }

  const MatrixNN& getProcessNoiseCov() const { return processNoiseCov; }
  const MatrixKK& getMeasurementNoiseCov() const { return measurementNoiseCov; }

  /*			setter			*/
  CorrectionlessKalmanFilter& setMean( const VectorN& m ){ mean = m;			return *this; }
  CorrectionlessKalmanFilter& setCov( const MatrixNN& s ){ cov = s;			return *this; }

  CorrectionlessKalmanFilter& setTransitionMatrix( const MatrixNN& t ){ transitionMatrix = t;	return *this; }
  CorrectionlessKalmanFilter& setControlMatrix( const MatrixNM& c ){ controlMatrix = c;			return *this; }
  CorrectionlessKalmanFilter& setMeasurementMatrix( const MatrixKN& m ){ measurementMatrix = m;	return *this; }

  CorrectionlessKalmanFilter& setProcessNoiseCov( const MatrixNN& p ){ processNoiseCov = p;			return *this; }
  CorrectionlessKalmanFilter& setMeasurementNoiseCov( const MatrixKK& m ){ measurementNoiseCov = m;	return *this; }
public:
  VectorN mean;			// mean of the state
  MatrixNN cov;			// covariance of the state

  MatrixNN transitionMatrix;		//
  MatrixNM controlMatrix;			//
  MatrixKN measurementMatrix;		//
  MatrixNN processNoiseCov;		//
  MatrixKK measurementNoiseCov;	//

private:
  MatrixNK kalmanGain;
};
  }
}