% 设置中文字体
set(0,'defaultTextFontName', 'SimHei');

% 主函数：处理信号文件并绘制标签
function process_signal_files(type, input_dir, data_file,  output_dir)
    % 检查输入参数
    if nargin < 2
        error('至少需要指定处理类型(type)和输入路径(input_path)');
    end
    
    if nargin < 3
        output_dir = [];  % 默认输出到与输入相同的目录
    end

    fs = 100e6;  % 默认采样率100MHz
    
    % 验证处理类型
    valid_types = {'file', 'folder'};
    if ~ismember(lower(type), valid_types)
        error('无效的type');
    end
    
    
    if ~exist(output_dir, 'dir')
        mkdir(output_dir);
    end
    
    % 根据处理类型执行不同操作
    if strcmpi(type, 'file')
        % 处理单个文件
        process_single_file(input_dir, data_file,  output_dir, fs);
        
    else
        % 处理文件夹中的所有文件
        process_folder(input_dir, output_dir, fs);
    end
end

% 处理单个文件
function process_single_file(input_dir, data_file, output_dir, fs)


    % data_file = 'C:\Users\omni\Desktop\先锋杯\解压缩文件\K2T1_validate\K2T1_validate_01002.dat'
    % input_dir = 'C:\Users\omni\Desktop\先锋杯\解压缩文件\K2T1_validate'

    prex = 'K2T1_validate_';
    prex1 =  [input_dir '\'];
    filename = strrep(data_file, prex1, '') ;% 提取dat文件名，例如filename = 'K2T1_validate_01002.dat'
    
    % 移除前缀并分割扩展名
    num_with_ext = strrep(filename, prex, '');
    num_parts = strsplit(num_with_ext, '.');
    num_str = num_parts{1};  % 提取编号部分
    
    
    % 构建对应的标签文件名 
    label_name = sprintf ('K2T1_validate_label_% s.xlsx', num_str); %
    label_file = fullfile (input_dir, label_name);
    
    
    % 检查标签文件是否存在  
    if ~exist (label_file, 'file')  
	    warning (' 未找到对应的标签文件: % s', label_file);  
	    return;  
    end
    
    try
        % 读取标签数据
        % 使用readtable直接读取Excel文件，保持原始数值格式
                label_data = readtable(label_file, 'ReadVariableNames', false);
                
                % 检查数据有效性（至少需要1行数据，且前4列存在）
                if height(label_data) < 2  % 第1行是表头，第2行及以后是数据
                    error('标签文件数据不足（至少需要1行数据）');
                end
                if width(label_data) < 4
                    error('标签文件至少需要4列数据');
                end
        
                % 提取第2行及以后的前4列（跳过表头）
                data_rows = label_data(2:end, 1:4);
                
                % 将表格转换为数值矩阵
                double_matrix = table2array(data_rows);
                
                % 创建最终标签数据表
                label_data = array2table(double_matrix, 'VariableNames', {'fc', 'bw', 'start', 'end'});
                
                % 设置显示格式为长精度
                format long g;
        
        
        % 读取波形数据并绘制语谱图
        fig = read_and_plot_complex_signal(data_file,num_str, fs);
        % 保存原始语谱图
        output_file = fullfile(output_dir, [num_str, '.png']);
        saveas(fig, output_file);
        % 在语谱图上绘制标签黑框
        plot_labels(fig, label_data);
        
        % 保存带标签图像
        output_file = fullfile(output_dir, ['label_', num_str,'.png']);
        saveas(fig, output_file);
        close(fig);
        
        fprintf('已处理并保存: %s\n', output_file);
    catch ME
        fprintf('处理失败: %s - %s\n', data_file, ME.message);
    end
end

% 处理文件夹中的所有文件
function process_folder(input_dir, output_dir, fs)
    % 获取所有.dat文件
    file_pattern = fullfile(input_dir, '*.dat');
    data_files = dir(file_pattern);
    
    if isempty(data_files)
        warning('未找到.dat文件在目录: %s', input_dir);
        return;
    end
    
    % 处理每个文件
    for i = 1:length(data_files)
        data_file = fullfile(input_dir, data_files(i).name);
        try
            % 调用单个文件处理函数
            % input_dir
            % data_file
            % 调用修改后的函数，传入output_dir参数
            % 修改调用方式，确保参数数量匹配
            read_and_plot_complex_signal(data_file, num_str, fs, output_dir);
            
            fprintf('已处理并保存: %s\n', [num_str, '.png']);
        catch ME
            fprintf('处理失败: %s - %s\n', data_file, ME.message);
        end
    end
end

% 读取波形数据并绘制语谱图
function read_and_plot_complex_signal(file_path, num_str, fs, output_dir)
    % 打开文件
    fid = fopen(file_path, 'r');
    data = fread(fid, inf, 'int16');
    fclose(fid);
    
    % 分离I路和Q路数据并重构复信号
    i_data = data(1:2:end);
    q_data = data(2:2:end);
    complex_signal = i_data + 1j * q_data;
    
    % 计算语谱图
    window = 4096;
    overlap = window/2;
    nfft = window;
    [s, f, t] = spectrogram(complex_signal, window, overlap, nfft, fs);
    
    % 创建隐藏图形窗口
    fig = figure('visible', 'off');
    imagesc(f/1e6, t, 10*log10(abs(s.')));
    
    % 移除所有边框和刻度
    axis off;
    set(gca, 'Position', [0 0 1 1]);
    set(gcf, 'Color', 'none');
    
    % 保存图像
    output_file = fullfile(output_dir, [num_str, '.png']);
    saveas(fig, output_file);
    close(fig);
end
    % 计算时间轴
    num_samples = length(complex_signal);
    t_sec = (0:num_samples-1) / fs;
    total_duration = t_sec(end);
    
    % 计算语谱图
    window = 4096;
    overlap = window/2;
    nfft = window;
    [s, f, t] = spectrogram(complex_signal, window, overlap, nfft, fs);
    % [s, f, t] = spectrogram(i_data, window, overlap, nfft, fs);
    
    % 绘制语谱图
    fig = figure('Position', [100, 100, 1000, 800]);
    
    % 调整语谱图方向：频率从左到右，时间从上到下
    imagesc(f/1e6, t, 10*log10(abs(s.')));  % 能量单位为dB

    
    % % 设置标题和坐标轴
    % title([num_str,'信号语谱图 ' ]);
    % xlabel('频率 (MHz)');
    % ylabel('时间 (秒)');
    % 
    % % 设置坐标轴刻度
    % ax = gca;
    % ax.XTick = 0:10:100;
    % ax.YTick = 0:0.01:total_duration;
    % % colorbar;
end

% 在语谱图上绘制标签黑框
function plot_labels(fig, label_data)
    % 确保图形处于活动状态
    figure(fig);
    hold on;
    
    % 提取数据
    fc = label_data.fc;       % 中心频率（Hz）
    bw = label_data.bw;       % 带宽（Hz）
    start_time = label_data.start;  % 开始时间（s）
    end_time = label_data.end;      % 结束时间（s）
    
    % 获取当前坐标轴范围
    ax = gca;
    y_lim = ax.YLim;
    
    % 直接绘制每个标签框（不合并）
    for i = 1:length(fc)
        % 计算频率边界（转换为MHz）
        f_low = (fc(i) - bw(i)/2) / 1e6;  % 下界
        f_high = (fc(i) + bw(i)/2) / 1e6;  % 上界
        
        % 调整时间坐标方向（不翻转y轴）
        start_y = start_time(i);  % 直接使用原始时间值
        end_y = end_time(i);
        time_len = end_time(i) - start_time(i);
        
        % 绘制矩形框
        rectangle('Position', [f_low, start_y, f_high - f_low, time_len],'EdgeColor', 'black', 'LineWidth', 1.5, 'FaceColor', 'none')
    end
    hold off;
end


% 绘制制定data文件的语谱图以及对应标签
process_signal_files('file', 'C:\Users\omni\Desktop\先锋杯\解压缩文件\K2T1_validate', 'C:\Users\omni\Desktop\先锋杯\解压缩文件\K2T1_validate\K2T1_validate_01003.dat', 'C:\Users\omni\Desktop\先锋杯\解压缩文件\labels');
% 批量绘制文件夹中所有dat文件的语谱图以及对应标签
% process_signal_files('folder', 'C:\Users\omni\Desktop\先锋杯\解压缩文件\K2T1_validate',  [],'C:\Users\omni\Desktop\先锋杯\解压缩文件\labels');




