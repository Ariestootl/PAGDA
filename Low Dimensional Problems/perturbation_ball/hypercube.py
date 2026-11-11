import matplotlib.pyplot as plt
import numpy as np
from itertools import product, combinations

# Parameters
d = 3                
r = 1.0              
num_samples = 10000  

side_limit = r / np.sqrt(d)

# Draw continuous uniform samples in [0, 1]
rand_vals = np.random.rand(num_samples, d)

# Generate directional signs (-1 or +1)
# (Using 50/50 probability here to visualize the full domain)
probs = 0.5 * np.ones((num_samples, d))
signs = 2.0 * (np.random.rand(num_samples, d) < probs).astype(float) - 1.0

# Calculate perturbation points
pert_samples = side_limit * rand_vals * signs
fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111, projection='3d')

# -------------------------------------------------------------------
#Hypercube Wireframe Edges
# -------------------------------------------------------------------
# corners = np.array(list(product([-side_limit, side_limit], repeat=3)))

# # Draw the 12 edges of the 3D cube
# for start, end in combinations(corners, 2):
#     # Connect vertices that differ in exactly one coordinate axis
#     if np.isclose(np.linalg.norm(start - end), 2 * side_limit):
#         ax.plot3D(*zip(start, end), color='red', linewidth=1.8, linestyle='--')

# Highlight the 8 corners where the cube touches the sphere
# ax.scatter(
#     corners[:, 0], corners[:, 1], corners[:, 2], 
#     color='black', s=50, zorder=5, label='Cube Corners (Touch Sphere)'
# )

# -------------------------------------------------------------------
# 5. Scatter Guo et al. Sampled Points
# -------------------------------------------------------------------
ax.scatter(
    pert_samples[:, 0], pert_samples[:, 1], pert_samples[:, 2], 
    c='crimson', s=4, alpha=0.4, label='Guo et al. Perturbation Samples'
)

# -------------------------------------------------------------------
# 6. Formatting & Display
# -------------------------------------------------------------------
ax.set_xlim([-r * 1.1, r * 1.1])
ax.set_ylim([-r * 1.1, r * 1.1])
ax.set_zlim([-r * 1.1, r * 1.1])

ax.set_xlabel('X (Axis 1)')
ax.set_ylabel('Y (Axis 2)')
ax.set_zlabel('Z (Axis 3)')
ax.set_title(
    f'Guo et al. Hypercube $[{-side_limit:.2f}, {side_limit:.2f}]^3$\n',
    fontsize=12, pad=15
)

# Equal aspect ratio for proper 3D proportions
ax.set_box_aspect([1, 1, 1])
ax.legend(loc='upper right')

plt.tight_layout()
plt.show()