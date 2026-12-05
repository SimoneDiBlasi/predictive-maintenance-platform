using System;
using System.Collections.Generic;
using System.Text;

namespace PredictiveMaintenance.Core.Interfaces.Http;

public interface IHttpService
{
    Task<TResponse?> GetAsync<TResponse>(string endpoint, CancellationToken cancellationToken = default);

    Task<TResponse?> PostAsync<TRequest, TResponse>(string endpoint, TRequest content, CancellationToken cancellationToken = default);

    Task<TResponse?> PutAsync<TRequest, TResponse>(string endpoint, TRequest content, CancellationToken cancellationToken = default);

    Task<TResponse?> PatchAsync<TRequest, TResponse>(string endpoint, TRequest content, CancellationToken cancellationToken = default);

    Task DeleteAsync(string endpoint, CancellationToken cancellationToken = default);
}
