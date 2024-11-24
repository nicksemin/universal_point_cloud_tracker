#include "sensor_msgs/msgs/point_cloud2.hpp"

class AbstractTracker {
    public:
        virtual void pointsCallback(const std::shared_) = 0;

        virtual void pubishObjects() = 0;

        virtual ~AbstractTracker() = default;
}