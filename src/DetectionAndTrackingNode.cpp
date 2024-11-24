#include "rclcpp/rclcpp.hpp"

class DetectionAndTrackingNode : public rclcpp::Node
{
    public:
        DetectionAndTrackingNode() : Node("detection_and_tracking_node")
        {
            
        }
    private:
            
};

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<DetectionAndTrackingNode>());
    rclcpp::shutdown();
    return 0;
}