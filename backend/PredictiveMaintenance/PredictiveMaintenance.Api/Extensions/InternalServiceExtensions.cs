using Microsoft.Extensions.DependencyInjection;
using PredictiveMaintenance.Core.Interfaces.Http;
using PredictiveMaintenance.Handlers.Handlers.Http;

namespace PredictiveMaintenance.Api.Extensions;

public static class InternalServiceExtensions
{
    /// <summary>
    /// Registers internal application services.
    /// </summary>
    public static IServiceCollection AddInternalServices(this IServiceCollection services)
    {
        services.AddTransient<IHttpServiceFactory, HttpServiceFactory>();
        return services;
    }
}
