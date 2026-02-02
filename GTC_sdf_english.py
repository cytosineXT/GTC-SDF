import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from einops import rearrange, pack
from torch.nn import ModuleList
from net.utils import transform_to_log_coordinates

# ----------------- Geometry Utils -----------------
def l2norm(t):
    return F.normalize(t, dim=-1, p=2)

def jxtget_face_coords(vertices, face_indices):
    batch_size, num_faces, num_vertices_per_face = face_indices.shape
    reshaped_face_indices = face_indices.reshape(batch_size, -1).long()
    face_coords = torch.gather(
        vertices, 1,
        reshaped_face_indices.unsqueeze(-1).expand(-1, -1, vertices.shape[-1])
    )
    face_coords = face_coords.reshape(batch_size, num_faces, num_vertices_per_face, -1)
    return face_coords

def coords_interangle(x, y, eps=1e-5):
    edge_vector = x - y
    normv = l2norm(edge_vector)
    normdot = -(normv * torch.cat((normv[..., -1:], normv[..., :-1]), dim=3)).sum(dim=2)
    normdot = torch.clamp(normdot, -1 + eps, 1 - eps)
    radians = torch.acos(normdot)
    return radians

def get_derived_face_features(face_coords):
    shifted = torch.cat((face_coords[:, :, -1:], face_coords[:, :, :-1]), dim=2)
    
    edge1, edge2, *_ = (face_coords - shifted).unbind(dim=2)
    normals = l2norm(torch.cross(edge1, edge2, dim=-1))
    area = torch.cross(edge1, edge2, dim=-1).norm(dim=-1, keepdim=True) * 0.5
    
    angles = coords_interangle(face_coords, shifted)
    
    return dict(normals=normals, area=area, angles=angles)


# ----------------- Attention Pooling Module -----------------
class AttentionPooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score_net = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1)
        )

    def forward(self, x, mask=None):
        scores = self.score_net(x).squeeze(-1) # [B, N]
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        attn_weights = F.softmax(scores, dim=1).unsqueeze(-1) # [B, N, 1]
        context = (x * attn_weights).sum(dim=1)
        return context


# ----------------- Encoder -----------------
class GTCEncoder(nn.Module):
    def __init__(self,
                 dim_coor_embed=64,
                 dim_area_embed=16,
                 dim_normal_embed=64,
                 dim_angle_embed=16,
                 encoder_dims_through_depth=(64, 128, 256, 256, 256),
                 attn_encoder_depth=1,
                 attn_dropout=0.,
                 pooling_type='cls'
        ):
        super().__init__()
        
        self.pooling_type = pooling_type.lower()

        self.coor_embed = nn.Linear(9, 9 * dim_coor_embed)
        self.area_embed = nn.Linear(1, dim_area_embed)
        self.normal_embed = nn.Linear(3, 3 * dim_normal_embed)
        self.angle_embed = nn.Linear(3, 3 * dim_angle_embed)

        init_dim = (dim_coor_embed * 9) + (dim_angle_embed * 3) + (dim_normal_embed * 3) + dim_area_embed
        
        init_encoder_dim, *encoder_dims = encoder_dims_through_depth
        
        sageconv_kwargs = dict(normalize=True, project=True)

        self.init_sage_conv = SAGEConv(init_dim, init_encoder_dim, **sageconv_kwargs)
        self.init_encoder_act_and_norm = nn.Sequential(
            nn.SiLU(),
            nn.LayerNorm(init_encoder_dim)
        )
        
        self.encoders = ModuleList([])
        self.encoder_act_and_norm = ModuleList([])
        
        curr_dim = init_encoder_dim
        for dim_layer in encoder_dims:
            self.encoders.append(SAGEConv(curr_dim, dim_layer, **sageconv_kwargs))
            self.encoder_act_and_norm.append(nn.Sequential(
                nn.SiLU(),
                nn.LayerNorm(dim_layer)
            ))
            curr_dim = dim_layer
        
        self.final_dim = curr_dim
        
        if self.pooling_type == 'cls':
            self.cls_token = nn.Parameter(torch.randn(1, 1, curr_dim))
        elif self.pooling_type == 'ap':
            self.attn_pooling = AttentionPooling(curr_dim)
        
        self.encoder_attn_blocks = ModuleList([
            nn.TransformerEncoderLayer(d_model=curr_dim, nhead=8, dropout=attn_dropout, batch_first=True)
            for _ in range(attn_encoder_depth)
        ])

    def forward(self, vertices, faces, face_edges, face_mask=None):
        B = vertices.shape[0]

        # 1. Feature Extraction
        face_coords = jxtget_face_coords(vertices, faces)
        derived_features = get_derived_face_features(face_coords)

        face_coords_flat = rearrange(face_coords, 'b nf nv c -> b nf (nv c)')
        face_coor_embed = self.coor_embed(face_coords_flat)
        area_embed = self.area_embed(derived_features['area'])
        normal_embed = self.normal_embed(derived_features['normals'])
        angle_embed = self.angle_embed(derived_features['angles'])

        face_embed, _ = pack([face_coor_embed, angle_embed, area_embed, normal_embed], 'b nf *')

        # 2. GNN
        orig_face_embed_shape = face_embed.shape
        face_embed = face_embed.reshape(-1, face_embed.shape[-1])
        
        face_edges_flat = face_edges.permute(0, 2, 1).reshape(2, -1)

        face_embed = self.init_sage_conv(face_embed, face_edges_flat)
        face_embed = self.init_encoder_act_and_norm(face_embed)

        for conv, act_norm in zip(self.encoders, self.encoder_act_and_norm):
            face_embed = conv(face_embed, face_edges_flat)
            face_embed = act_norm(face_embed)

        face_embed = face_embed.reshape(orig_face_embed_shape[0], orig_face_embed_shape[1], -1)

        # 3. Transformer & Pooling Preparation
        if face_mask is not None:
            key_padding_mask = ~face_mask 
        else:
            key_padding_mask = torch.zeros((B, face_embed.shape[1]), dtype=torch.bool, device=face_embed.device)

        if self.pooling_type == 'cls':
            cls_tokens = self.cls_token.expand(B, -1, -1)
            face_embed = torch.cat((cls_tokens, face_embed), dim=1)
            cls_mask = torch.zeros((B, 1), dtype=torch.bool, device=face_embed.device)
            key_padding_mask = torch.cat((cls_mask, key_padding_mask), dim=1)

        # 4. Transformer
        for attn_layer in self.encoder_attn_blocks:
            face_embed = attn_layer(face_embed, src_key_padding_mask=key_padding_mask)

        # 5. Pooling
        if self.pooling_type == 'cls':
            latent = face_embed[:, 0, :]
            face_embed_seq = face_embed[:, 1:, :] 
        elif self.pooling_type == 'ap':
            latent = self.attn_pooling(face_embed, mask=face_mask)
            face_embed_seq = face_embed
        elif self.pooling_type == 'max':
            if face_mask is not None:
                masked_features = face_embed.masked_fill(~face_mask.unsqueeze(-1), -1e9)
                latent = masked_features.max(dim=1)[0]
            else:
                latent = face_embed.max(dim=1)[0]
            face_embed_seq = face_embed
        elif self.pooling_type == 'mean':
            if face_mask is not None:
                mask_expanded = face_mask.unsqueeze(-1).float()
                sum_features = (face_embed * mask_expanded).sum(dim=1)
                valid_counts = mask_expanded.sum(dim=1).clamp(min=1.0)
                latent = sum_features / valid_counts
            else:
                latent = face_embed.mean(dim=1)
            face_embed_seq = face_embed
        else:
            raise ValueError(f"Unknown pooling type: {self.pooling_type}")

        return latent, face_embed_seq


# ----------------- Mesh Decoder -----------------
class MeshDecoder(nn.Module):
    def __init__(self, latent_dim=576, hidden_dims=(256, 128, 64), out_dim=3):
        super().__init__()
        self.layers = ModuleList()
        curr_dim = latent_dim + latent_dim
        for dim in hidden_dims:
            self.layers.append(SAGEConv(curr_dim, dim, normalize=True, project=True))
            curr_dim = dim
        self.out_layer = nn.Linear(curr_dim, out_dim)

    def forward(self, face_embed, latent, face_edges):
        B, N, D = face_embed.shape
        latent_expanded = latent.unsqueeze(1).expand(-1, N, -1)
        x_batched = torch.cat([face_embed, latent_expanded], dim=-1)
        x_flat = x_batched.reshape(-1, x_batched.shape[-1])
        face_edges_flat = face_edges.permute(0, 2, 1).reshape(2, -1)

        for conv in self.layers:
            x_flat = F.silu(conv(x_flat, face_edges_flat))
        
        out_flat = self.out_layer(x_flat)
        output = out_flat.reshape(B, N, -1)
        return output


# ----------------- SDF Decoder -----------------
class SDFDecoder(nn.Module):
    def __init__(self, latent_dim=256, hidden_dim=576, dropout_prob=0.2): #hidden_dim > latent_dim+3
        super().__init__()
        self.input_dim = latent_dim + 3
        self.hidden_dim = hidden_dim
        
        def wn(layer):
            return torch.nn.utils.weight_norm(layer)

        self.fc0 = wn(nn.Linear(self.input_dim, hidden_dim))
        self.fc1 = wn(nn.Linear(hidden_dim, hidden_dim))
        self.fc2 = wn(nn.Linear(hidden_dim, hidden_dim))
        self.fc3 = wn(nn.Linear(hidden_dim, hidden_dim - self.input_dim))

        self.fc4 = wn(nn.Linear(hidden_dim, hidden_dim))
        self.fc5 = wn(nn.Linear(hidden_dim, hidden_dim))
        self.fc6 = wn(nn.Linear(hidden_dim, hidden_dim))
        self.fc7 = nn.Linear(hidden_dim, 1)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_prob)
        self.tanh = nn.Tanh()

    def forward(self, coords, latent):
        B, N, _ = coords.shape
        latent_expanded = latent.unsqueeze(1).expand(-1, N, -1)
        x_input = torch.cat([latent_expanded, coords], dim=-1)
        x = x_input.reshape(-1, self.input_dim)
        inputs_skip = x.clone()

        x = self.dropout(self.relu(self.fc0(x)))
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.relu(self.fc2(x)))
        x = self.dropout(self.relu(self.fc3(x)))

        x = torch.cat([x, inputs_skip], dim=1) 

        x = self.dropout(self.relu(self.fc4(x)))
        x = self.dropout(self.relu(self.fc5(x)))
        x = self.dropout(self.relu(self.fc6(x)))

        x = self.tanh(self.fc7(x))
        return x.reshape(B, N, 1)

# CNN Decoder V0
class RCSDecoder(nn.Module): # Decoder: 46191507 (46.192M) 
    def __init__(self, latent_dim=256, middim=128):
        super().__init__()
        
        # 1. Conditioning Layers
        self.latent_proj = nn.Linear(latent_dim, middim * 2250) 

        self.incident_angle_linear1 = nn.Linear(2, 2250) 
        self.emfreq_embed1 = nn.Linear(1, 2250)
        
        self.fc1d1 = nn.Linear(2250, 45*90)
        
        self.incident_angle_linear2 = nn.Linear(2, 4050)
        self.emfreq_embed2 = nn.Linear(1, 4050)

        # 2. Upsampling Layers
        self.upconv1 = nn.ConvTranspose2d(middim, int(middim/2), kernel_size=2, stride=2)
        self.bn1 = nn.BatchNorm2d(int(middim/2))
        self.conv1_1 = nn.Conv2d(int(middim/2), int(middim/2), kernel_size=3, stride=1, padding=1)
        self.conv1_2 = nn.Conv2d(int(middim/2), int(middim/2), kernel_size=3, stride=1, padding=1)
        self.bn1_1 = nn.BatchNorm2d(int(middim/2))
        self.bn1_2 = nn.BatchNorm2d(int(middim/2))
        
        self.upconv2 = nn.ConvTranspose2d(int(middim/2), int(middim/4), kernel_size=2, stride=2)
        self.bn2 = nn.BatchNorm2d(int(middim/4))
        self.conv2_1 = nn.Conv2d(int(middim/4), int(middim/4), kernel_size=3, stride=1, padding=1)
        self.conv2_2 = nn.Conv2d(int(middim/4), int(middim/4), kernel_size=3, stride=1, padding=1)
        self.bn2_1 = nn.BatchNorm2d(int(middim/4))
        self.bn2_2 = nn.BatchNorm2d(int(middim/4))
        
        self.upconv3 = nn.ConvTranspose2d(int(middim/4), int(middim/8), kernel_size=2, stride=2)
        self.bn3 = nn.BatchNorm2d(int(middim/8))
        self.conv3_1 = nn.Conv2d(int(middim/8), int(middim/8), kernel_size=3, stride=1, padding=1)
        self.conv3_2 = nn.Conv2d(int(middim/8), int(middim/8), kernel_size=3, stride=1, padding=1)
        self.bn3_1 = nn.BatchNorm2d(int(middim/8))
        self.bn3_2 = nn.BatchNorm2d(int(middim/8))
        
        self.conv1x1 = nn.Conv2d(int(middim/8), 1, kernel_size=1, stride=1, padding=0)

    def forward(self, latent, in_em):
        """
        latent: [B, Latent_Dim]
        in_em: [B, 4] Tensor OR List [plane_ids, theta, phi, freq]
        """
        device = latent.device
        
        if isinstance(in_em, list):
            # [plane_ids(list/tuple), theta(Tensor), phi(Tensor), freq(Tensor)]
            theta = in_em[1].to(device).float()
            phi = in_em[2].to(device).float()
            freq_raw = in_em[3].to(device).unsqueeze(1).float()
        else:
            theta = in_em[:, 1].float()
            phi = in_em[:, 2].float()
            freq_raw = in_em[:, 3].unsqueeze(1).float()

        in_angle = torch.stack([theta/180.0, phi/360.0], dim=1)
        freq_log = transform_to_log_coordinates(freq_raw).to(device)
        in_freq = freq_log
        
        # 2. Embedding Layers
        condangle1 = self.incident_angle_linear1(in_angle)
        condangle2 = self.incident_angle_linear2(in_angle)
        
        condfreq1 = self.emfreq_embed1(in_freq)
        condfreq2 = self.emfreq_embed2(in_freq)
        
        # 3. Latent Projection & 1D Stage
        x = self.latent_proj(latent)
        x = x.view(x.size(0), -1, 2250) # [B, middim, 2250]
        
        x = x + condangle1.unsqueeze(1)
        x = x + condfreq1.unsqueeze(1)
        
        x = self.fc1d1(x) 
        
        x = x + condangle2.unsqueeze(1)
        x = x + condfreq2.unsqueeze(1)
        
        # Reshape to 2D
        x = x.reshape(x.size(0), -1, 45, 90) # [B, 64, 45, 90]
        
        # 4. 2D Upsampling Stage
        x = self.upconv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv1_1(x)
        x = self.bn1_1(x)
        x = F.relu(x)
        x = self.conv1_2(x)
        x = self.bn1_2(x)
        x = F.relu(x)
        
        x = self.upconv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.conv2_1(x)
        x = self.bn2_1(x)
        x = F.relu(x)
        x = self.conv2_2(x)
        x = self.bn2_2(x)
        x = F.relu(x)
        
        x = self.upconv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.conv3_1(x)
        x = self.bn3_1(x)
        x = F.relu(x)
        x = self.conv3_2(x)
        x = self.bn3_2(x)
        x = F.relu(x)
        
        x = self.conv1x1(x) # -> [B, 1, 360, 720]
        
        return x.squeeze(1)


# ----------------- Unified Network (GTCNet) -----------------
class GTCNet(nn.Module):
    def __init__(self, encoder, mesh_decoder=None, sdf_decoder=None, rcs_decoder=None):
        super().__init__()
        self.encoder = encoder
        self.mesh_decoder = mesh_decoder
        self.sdf_decoder = sdf_decoder
        self.rcs_decoder = rcs_decoder

    def forward(self, vertices, faces, face_edges, task='mesh2mesh', 
                query_points=None, face_mask=None, in_em=None, freeze=False):
        
        
        if freeze:
            # with torch.no_grad():
            latent, face_embed = self.encoder(vertices, faces, face_edges, face_mask=face_mask)
            latent = latent.detach()
            face_embed = face_embed.detach()
        else:
            latent, face_embed = self.encoder(vertices, faces, face_edges, face_mask=face_mask)

        if task == 'mesh2mesh':
            if self.mesh_decoder is None: raise ValueError("MeshDecoder is not initialized.")
            return self.mesh_decoder(face_embed, latent, face_edges)
            
        elif task == 'mesh2sdf':
            if self.sdf_decoder is None: raise ValueError("SDFDecoder is not initialized.")
            assert query_points is not None, "SDF need query_points"
            return self.sdf_decoder(query_points, latent)
            
        elif task == 'mesh2rcs':
            if self.rcs_decoder is None: raise ValueError("RCSDecoder is not initialized.")
            assert in_em is not None, "RCS need in_em parameters"
            return self.rcs_decoder(latent, in_em)
            
        else:
            raise ValueError(f"Unknown task type: {task}")