#ifndef PEOPLE_TRACKER_HPP
#define PEOPLE_TRACKER_HPP

#include <vector>
#include <unordered_map>
#include <limits>
#include <Eigen/Dense>
#include <boost/optional.hpp>
// #include <opencv2/opencv.hpp>

#include <alg/data_association.hpp>
#include <alg/nearest_neighbor_association.hpp>

#include <universal_point_cloud_tracker/box.hpp>
#include <kalman_tracker/kalman_tracker.hpp>

namespace kkl {
  namespace alg {

/**
 * @brief definition of the distance between tracker and observation for data association
 */
template<>
boost::optional<double> distance(const std::shared_ptr<hdl_people_tracking::KalmanTracker>& tracker, const Box& observation) {
  Eigen::Vector3d pos(observation.position[0], observation.position[1], observation.position[2]);
  double sq_mahalanobis = tracker->squaredMahalanobisDistance(pos);

  // gating
  if(sq_mahalanobis > pow(3.0, 2) || (tracker->position() - pos).norm() > 1.5) {
    return boost::none;
  }
  return -kkl::math::gaussianProbMul(tracker->position(), tracker->positionCov(), pos);
}
  }
}

namespace hdl_people_tracking {

/**
 * @brief People tracker
 */
class PeopleTracker {
public:
  PeopleTracker() {
    id_gen = 0;
    human_radius = 0.4;
    remove_trace_thresh = 1.0;
    other_lidar_transform_ = Eigen::Isometry3d::Identity();

    data_association.reset(new kkl::alg::NearestNeighborAssociation<KalmanTracker::Ptr, Box>());
//    data_association.reset(new kkl::alg::GlobalNearestNeighborAssociation<KalmanTracker::Ptr, VisualDetection>());
  }

  /**
   * @brief predict people states
   * @param time  current time
   */
  void predict(const rclcpp::Time& time) {
    for(auto& person : people) {
      person->predict(time);
    }
    for (auto& removed_person : removed_people) {
      removed_person->predict(time);
    }
  }

  /**
   * @brief set the transformation to other LiDAR for all trackers
   * @param transform    transformation matrix
   */
  void setOtherLidarTransform(const Eigen::Isometry3d& transform) {
    other_lidar_transform_ = transform;
    // Set transform for existing trackers
    for(auto& person : people) {
      person->setOtherLidarTransform(transform);
    }
    for(auto& person : removed_people) {
      person->setOtherLidarTransform(transform);
    }
  }

  struct AvailableTrack {
    long id;
    Eigen::Vector3d position;
    double timestamp;
  };

  /**
   * @brief set available tracks for reuse (with position information)
   * @param available_tracks    vector of available tracks from other sensors
   */
  void setAvailableTracks(const std::vector<AvailableTrack>& available_tracks) {
    available_tracks_ = available_tracks;
  }

  /**
   * @brief correct people states
   * @param time          current time
   * @param detections    detections
   */
  void correct(const rclcpp::Time& time, const std::vector<Box>& detections) {
    // data association
    std::vector<bool> associated(detections.size(), false);
    auto associations = data_association->associate(people, detections);
    for(const auto& assoc : associations) {
      associated[assoc.observation] = true;
      const auto& observation = detections[assoc.observation].position;
      Eigen::Vector3d observation_pos(observation[0], observation[1], observation[2]);
      people[assoc.tracker]->correct(time, observation_pos, detections[assoc.observation]);
    }

    // generate new tracks
    for(int i=0; i<detections.size(); i++) {
      if(!associated[i]) {
        // check if the detection is far from existing tracks
        const auto& observation = detections[i].position;
        Eigen::Vector3d observation_pos(observation[0], observation[1], observation[2]);

        bool close_to_tracker = false;
        for(const auto& person : people) {

          if((person->position() - observation_pos).norm() < human_radius * 2.0) {
            close_to_tracker = true;
            break;
          }
        }

        if(close_to_tracker) {
          continue;
        }

        // Find the nearest available track based on position
        long track_id = id_gen++;
        double min_distance = std::numeric_limits<double>::max();
        int best_track_idx = -1;
        
        for (int idx = 0; idx < available_tracks_.size(); idx++) {
          double distance = (available_tracks_[idx].position - observation_pos).norm();
          if (distance < min_distance && distance < human_radius * 3.0) {  // Within reasonable distance
            min_distance = distance;
            best_track_idx = idx;
          }
        }
        
        bool from_handover = false;
        if (best_track_idx >= 0) {
          track_id = available_tracks_[best_track_idx].id;
          from_handover = true;
          RCLCPP_INFO(rclcpp::get_logger("people_tracker"),
                     "Reusing track ID %ld for new detection (distance: %.2fm)",
                     track_id, min_distance);
          // Remove the used track from available list
          available_tracks_.erase(available_tracks_.begin() + best_track_idx);
        } else {
          track_id = id_gen++;
        }

        KalmanTracker::Ptr tracker(new KalmanTracker(track_id, time, observation_pos, boost::any(), from_handover));
        tracker->setOtherLidarTransform(other_lidar_transform_);
        people.push_back(tracker);
      }
    }

    // remove tracks with large covariance
    auto remove_loc = std::partition(people.begin(), people.end(), [&](const KalmanTracker::Ptr& tracker) {
      return tracker->positionCov().trace() < remove_trace_thresh;
    });
    // We dont need to clear the container bc we want to know the position of each track after time
    
    for (auto it = remove_loc; it != people.end(); ++it) {
      // (*it)->setNewEstimatedPosition((*it)->position());
      (*it)->setAsRemoved();
    }

    // removed_people.clear();
    std::copy(remove_loc, people.end(), std::back_inserter(removed_people));
    people.erase(remove_loc, people.end());
  }

public:
  long id_gen;                  // track ID which will be assigned to the next new track
  double human_radius;          // new tracks must be far from existing tracks than this value
  double remove_trace_thresh;   // tracks with larger covariance trace than this will be removed

  std::vector<KalmanTracker::Ptr> people;
  std::vector<KalmanTracker::Ptr> removed_people;
  std::unique_ptr<kkl::alg::DataAssociation<KalmanTracker::Ptr, Box>> data_association;

private:
  Eigen::Isometry3d other_lidar_transform_;  // Transform to other LiDAR location
  std::vector<AvailableTrack> available_tracks_;    // Available tracks from other sensors
};

}

#endif // PEOPLE_TRACKER_HPP