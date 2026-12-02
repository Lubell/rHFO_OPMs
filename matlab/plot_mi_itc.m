function plot_mi_itc(r, outFile)
% PLOT_MI_ITC  Figure 7: mean MI of the ITC time courses (output of mi_itc_over_time).
%   MI in bits, mean over participants, -10 to 120 ms, one shared colour scale, each
%   sensor at its array position. The under-eye ERG is the reference of every MI
%   value, so its slot is an empty labelled panel.
%   plot_mi_itc(r, outFile) also writes outFile.png and outFile.pdf.

c = study_config();
t = r.bits.times * 1e3;                             % ms
win = [-10 120];
show = t >= win(1) - 1e-6 & t <= win(2) + 1e-6;
vals = r.bits.mean(:, :, show);
lim = [min(vals, [], 'all') max(vals, [], 'all')];
figure('Name', 'ITC MI, mean over participants (bits)', 'Color', 'w', 'Position', [0 0 1750 1000]);
for ch = 1:numel(c.sensorChannels)
    subplot(4, 5, c.arrayGrid(ch));
    m = squeeze(r.bits.mean(ch, :, show));
    h = pcolor(t(show), r.freqs, m);                   % same data underneath: hides the white seams
    set(h, 'EdgeColor', 'flat'); hold on               % contourf leaves in vector PDFs
    contourf(t(show), r.freqs, m, 40, 'linecolor', 'none');
    set(gca, 'clim', lim, 'yscale', 'log', 'ytick', round(r.freqs), 'xlim', win, ...
        'ylim', r.freqs([1 end]), 'xtick', 0:50:100, 'box', 'on', 'layer', 'top');
    label = c.sensorLabels{ch};
    if all(isstrprop(label, 'digit')), label = ['OPM ' label]; end
    title(label);
end
cb = colorbar('Position', [0.92 0.11 0.015 0.2]);
cb.Label.String = 'Mutual information (bits)';

subplot(4, 5, c.arrayGrid(c.ergChannel));           % placeholder for the reference
set(gca, 'xtick', [], 'ytick', [], 'box', 'on', 'xlim', [0 1], 'ylim', [0 1]);
text(0.5, 0.5, {'ERG under', '(reference)'}, 'HorizontalAlignment', 'center', 'FontSize', 12);

% shared axis labels, outside the grid
axes('Position', [0 0 1 1], 'Visible', 'off', 'xlim', [0 1], 'ylim', [0 1], 'HitTest', 'off');
text(0.5, 0.04, 'Time (ms)', 'HorizontalAlignment', 'center', 'FontSize', 16);
text(0.075, 0.5, 'Frequency (Hz)', 'HorizontalAlignment', 'center', 'FontSize', 16, 'Rotation', 90);

if nargin > 1                                       % painters: OpenGL export fails headless
    set(gcf, 'PaperPositionMode', 'auto', 'InvertHardcopy', 'off');
    pos = get(gcf, 'PaperPosition');
    set(gcf, 'PaperSize', pos(3:4));
    print(gcf, '-dpng', '-r300', '-painters', [outFile '.png']);
    print(gcf, '-dpdf', '-painters', [outFile '.pdf']);
end
end
