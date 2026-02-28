/**
 * @file camera_controller.h
 * @brief 纯 C++ Arcball 轨道相机控制器
 *
 * Step 7.1 — 为实时交互前端提供第一人称 / 轨道漫游支持。
 *
 * 功能:
 *   - 鼠标左键拖拽: Arcball 旋转 (Yaw / Pitch)
 *   - 鼠标右键拖拽: Pan 平移
 *   - 滚轮: Dolly 缩放 (改变观察距离)
 *   - WASD / QE: 键盘平移 (前后左右上下)
 *   - 每帧输出 row-major view_matrix[16] + Camera struct
 *
 * 零依赖: 不引入 GLM / Eigen / simd，全部手写极简数学。
 */

#ifndef MSLGS_CAMERA_CONTROLLER_H
#define MSLGS_CAMERA_CONTROLLER_H

#include <cmath>
#include <cstring>
#include <algorithm>

namespace mslgs {

// ============================================================================
// 极简 3D 数学
// ============================================================================

struct Vec3 {
    float x, y, z;
    Vec3() : x(0), y(0), z(0) {}
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(Vec3 b) const { return {x+b.x, y+b.y, z+b.z}; }
    Vec3 operator-(Vec3 b) const { return {x-b.x, y-b.y, z-b.z}; }
    Vec3 operator*(float s) const { return {x*s, y*s, z*s}; }
    float dot(Vec3 b) const { return x*b.x + y*b.y + z*b.z; }
    Vec3 cross(Vec3 b) const {
        return {y*b.z - z*b.y, z*b.x - x*b.z, x*b.y - y*b.x};
    }
    float length() const { return std::sqrt(x*x + y*y + z*z); }
    Vec3 normalized() const {
        float l = length();
        return l > 1e-8f ? Vec3{x/l, y/l, z/l} : Vec3{0,0,1};
    }
};

// ============================================================================
// Arcball Camera Controller
// ============================================================================

class CameraController {
public:
    // 轨道参数
    Vec3  target  = {0, 0, 0};    ///< 观察目标点
    float distance = 5.0f;         ///< 相机到目标距离
    float yaw     = 0.0f;         ///< 水平旋转角 (弧度)
    float pitch   = 0.0f;         ///< 垂直仰角 (弧度, 限制 ±89°)

    // 灵敏度
    float rotate_speed = 0.005f;   ///< 鼠标旋转灵敏度 (弧度/像素)
    float pan_speed    = 0.005f;   ///< 鼠标平移灵敏度
    float zoom_speed   = 0.15f;    ///< 滚轮缩放灵敏度
    float move_speed   = 0.05f;    ///< 键盘移动速度 (世界单位/帧)

    // 投影参数
    float fov_y    = 60.0f;        ///< 垂直视场角 (度)
    float near_clip = 0.1f;
    float far_clip  = 100.0f;
    uint32_t viewport_w = 1280;
    uint32_t viewport_h = 720;

    // ── 输入事件 ──

    void on_mouse_drag(float dx, float dy, bool right_button) {
        if (right_button) {
            // Pan: 在相机局部坐标系中平移目标
            Vec3 right_dir, up_dir;
            get_right_up(right_dir, up_dir);
            target = target - right_dir * (dx * pan_speed * distance)
                            + up_dir * (dy * pan_speed * distance);
        } else {
            // Orbit: 旋转 yaw / pitch
            yaw   -= dx * rotate_speed;
            pitch += dy * rotate_speed;
            constexpr float kMaxPitch = 89.0f * (3.14159265f / 180.0f);
            pitch = std::clamp(pitch, -kMaxPitch, kMaxPitch);
        }
    }

    void on_scroll(float delta) {
        distance *= (1.0f - delta * zoom_speed);
        distance = std::max(distance, 0.01f);
    }

    void on_key_move(bool w, bool s, bool a, bool d, bool q, bool e) {
        Vec3 forward = get_forward();
        Vec3 right_dir, up_dir;
        get_right_up(right_dir, up_dir);

        Vec3 move = {0, 0, 0};
        if (w) move = move + forward * move_speed;
        if (s) move = move - forward * move_speed;
        if (a) move = move - right_dir * move_speed;
        if (d) move = move + right_dir * move_speed;
        if (q) move = move - up_dir * move_speed;
        if (e) move = move + up_dir * move_speed;
        target = target + move;
    }

    // ── 矩阵输出 ──

    /// 获取相机世界位置
    Vec3 get_eye() const {
        float cy = std::cos(yaw), sy = std::sin(yaw);
        float cp = std::cos(pitch), sp = std::sin(pitch);
        return {
            target.x + distance * cp * sy,
            target.y + distance * sp,
            target.z + distance * cp * cy
        };
    }

    /// 获取观察方向 (target - eye, normalized)
    Vec3 get_forward() const {
        return (target - get_eye()).normalized();
    }

    /// 获取 right / up 向量
    void get_right_up(Vec3& right_out, Vec3& up_out) const {
        Vec3 forward = get_forward();
        Vec3 world_up = {0, 1, 0};
        right_out = forward.cross(world_up).normalized();
        up_out = right_out.cross(forward).normalized();
    }

    /**
     * @brief 生成 row-major 4x4 View Matrix (world → camera)
     *
     * 标准 lookAt 矩阵, 兼容现有 frustum_cull / gpu_project 管线。
     *
     * 正 z 前方约定 (positive-z forward): 可见物体 z_cam > 0。
     * 匹配 test_cpu_pipeline 中的 view matrix 构造。
     */
    void get_view_matrix(float out[16]) const {
        Vec3 eye = get_eye();
        Vec3 f = (target - eye).normalized();
        Vec3 world_up = {0, 1, 0};
        Vec3 r = f.cross(world_up).normalized();
        Vec3 u = r.cross(f).normalized();

        // Row-major lookAt (positive-z forward):
        //   | rx  ry  rz  -r·eye |
        //   | ux  uy  uz  -u·eye |
        //   | fx  fy  fz  -f·eye |   ← forward NOT negated
        //   |  0   0   0    1    |
        std::memset(out, 0, 16 * sizeof(float));
        out[0]  =  r.x;  out[1]  =  r.y;  out[2]  =  r.z;  out[3]  = -r.dot(eye);
        out[4]  =  u.x;  out[5]  =  u.y;  out[6]  =  u.z;  out[7]  = -u.dot(eye);
        out[8]  =  f.x;  out[9]  =  f.y;  out[10] =  f.z;  out[11] = -f.dot(eye);
        out[12] =  0;    out[13] =  0;    out[14] =  0;    out[15] =  1;
    }

    /**
     * @brief 生成 row-major 4x4 Perspective Projection Matrix
     *
     * 正 z 前方约定: w_clip = +z_cam, z_ndc ∈ [-1,1]。
     * 匹配 test_cpu_pipeline 中的 projection 构造。
     */
    void get_proj_matrix(float out[16]) const {
        float aspect = (float)viewport_w / (float)viewport_h;
        float fov_rad = fov_y * (3.14159265f / 180.0f);
        float tan_half = std::tan(fov_rad * 0.5f);
        float f = 1.0f / tan_half;
        float fn = far_clip - near_clip;

        std::memset(out, 0, 16 * sizeof(float));
        out[0]  = f / aspect;
        out[5]  = f;
        out[10] = (far_clip + near_clip) / fn;            // (f+n)/(f-n)
        out[11] = -2.0f * far_clip * near_clip / fn;      // -2fn/(f-n)
        out[14] = 1.0f;                                    // w_clip = +z_cam
    }

    /**
     * @brief 填充 Camera 结构体 (供 frustum_cull 使用)
     */
    void fill_camera(float view_mat[16], float proj_mat[16],
                     float position[3]) const {
        get_view_matrix(view_mat);
        get_proj_matrix(proj_mat);
        Vec3 eye = get_eye();
        position[0] = eye.x;
        position[1] = eye.y;
        position[2] = eye.z;
    }

    /**
     * @brief 填充 ProjectionParamsCPU (供 gpu_project 使用)
     */
    void fill_projection_params(float view_mat[16], float proj_mat[16],
                                float& tan_fovx, float& tan_fovy,
                                float& focal_x, float& focal_y,
                                float& cx, float& cy) const {
        get_view_matrix(view_mat);
        get_proj_matrix(proj_mat);
        float fov_rad = fov_y * (3.14159265f / 180.0f);
        float aspect = (float)viewport_w / (float)viewport_h;
        tan_fovy = std::tan(fov_rad * 0.5f);
        tan_fovx = tan_fovy * aspect;
        focal_y = (float)viewport_h / (2.0f * tan_fovy);
        focal_x = (float)viewport_w / (2.0f * tan_fovx);
        cx = (float)viewport_w * 0.5f;
        cy = (float)viewport_h * 0.5f;
    }
};

}  // namespace mslgs

#endif  // MSLGS_CAMERA_CONTROLLER_H
